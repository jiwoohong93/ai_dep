import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from copy import deepcopy
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
from aif360.datasets import GermanDataset
import time

class TrainDataset(Dataset):
    def __init__(self, inputs, labels, sensitives):
        self.inputs = torch.from_numpy(inputs).float()
        self.labels = torch.from_numpy(labels).long()
        self.sensitives = torch.from_numpy(sensitives).long()

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, idx):
        return self.inputs[idx], self.labels[idx], self.sensitives[idx]


class Trainer:

    def __init__(self, args):
        # call args to self
        self.dataset = args.dataset
        self.seed = args.seed
        self.epochs = args.epochs
        self.batch_size = args.batch_size
        self.reg = args.reg
        self.lr = args.lr
        # settings
        torch.set_num_threads(8)
        np.random.seed(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is not available')
        if args.gpu < 0 or args.gpu >= torch.cuda.device_count():
            raise RuntimeError(f'GPU {args.gpu} is not available (device count: {torch.cuda.device_count()})')
        self.device = torch.device(f'cuda:{args.gpu}')
        torch.cuda.set_device(self.device)

    def _arrays_from_frame(self, frame):
        labels = frame['labels'].to_numpy().astype(int)
        sensitives = frame['sensitive'].to_numpy().astype(int)
        inputs = frame.drop(columns=['labels', 'sensitive']).to_numpy()
        return inputs, labels, sensitives

    def _build_data(self, train_df, valid_df, test_df):
        self.train_df = train_df.reset_index(drop=True)
        self.valid_df = valid_df.reset_index(drop=True)
        self.test_df = test_df.reset_index(drop=True)

        train_inputs, train_labels, train_sensitives = self._arrays_from_frame(self.train_df)
        val_inputs, val_labels, val_sensitives = self._arrays_from_frame(self.valid_df)
        test_inputs, test_labels, test_sensitives = self._arrays_from_frame(self.test_df)

        scaler = StandardScaler()
        scaler.fit(train_inputs)
        train_inputs = scaler.transform(train_inputs)
        val_inputs = scaler.transform(val_inputs)
        test_inputs = scaler.transform(test_inputs)

        self.datasets = {'train': {'inputs': train_inputs, 'labels': train_labels, 'sensitives': train_sensitives},
                         'val': {'inputs': val_inputs, 'labels': val_labels, 'sensitives': val_sensitives},
                         'test': {'inputs': test_inputs, 'labels': test_labels, 'sensitives': test_sensitives},
                         }
        self.input_dim = self.datasets['train']['inputs'].shape[1]
        self.weights = [1 - train_labels.mean(), train_labels.mean()]

    def _set_optimization(self):
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        layers = [self.input_dim, 128, 128, 64]
        layer = []
        for i in range(layers.__len__()-1):
            layer.append(nn.Linear(layers[i], layers[i+1]))
            layer.append(nn.ReLU())
            layer.append(nn.BatchNorm1d(layers[i+1]))
            layer.append(nn.Dropout(p=0.2))
        layer.append(nn.Linear(layers[-1], 2))        
        model = nn.Sequential(*layer).to(self.device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-4)
        pre_optimizer = torch.optim.Adam(model.parameters(), lr=self.lr*0.5, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
        configs = {'criterion': criterion,
                   'optimizer': optimizer,
                   'pre_optimizer': pre_optimizer,
                   'scheduler': scheduler}
        return model, configs

    def _compute_slide_penalty(self, pred, gamma=0.7, tau=0.1):
        term1_ = torch.relu(pred - gamma) / tau
        term2_ = torch.relu(pred - gamma - tau) / tau
        loss = term1_ - term2_
        return loss.mean()

    def _pretrain_single_iter(self, model, configs, inputs, labels, sensitives, reg):
        inputs = inputs.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True)
        sensitives = sensitives.to(self.device, non_blocking=True)
        logits = model(inputs)
        probs = torch.softmax(logits, dim=1)[:, 1]
        loss = configs['criterion'](logits, labels)
        if reg > 0.0:
            fair_0_ = self._compute_slide_penalty(probs[(sensitives == 0) * (labels == 1)])
            fair_1_ = self._compute_slide_penalty(probs[(sensitives == 1) * (labels == 1)])
            loss += reg * (fair_0_ - fair_1_).abs()
        configs['pre_optimizer'].zero_grad()
        loss.backward()
        configs['pre_optimizer'].step()
        return model, loss.item(), reg

    def _train_single_iter(self, model, configs, inputs, labels, sensitives, reg, step_scheduler=True, time_check=False):
        inputs = inputs.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True)
        sensitives = sensitives.to(self.device, non_blocking=True)
        logits = model(inputs)
        probs = torch.softmax(logits, dim=1)[:, 1]
        loss = configs['criterion'](logits, labels)
        if time_check:
            start_time = time.time()
        if reg > 0.0:
            fair_0_ = self._compute_slide_penalty(probs[(sensitives == 0) * (labels == 1)])
            fair_1_ = self._compute_slide_penalty(probs[(sensitives == 1) * (labels == 1)])
            loss += reg * (fair_0_ - fair_1_).abs()
        if time_check:
            end_time = time.time()
            add_time = end_time - start_time
        configs['optimizer'].zero_grad()
        loss.backward()
        configs['optimizer'].step()
        if step_scheduler:
            configs['scheduler'].step()
        if time_check:
            return model, loss.item(), reg, add_time
        return model, loss.item(), reg

    def _pretrain(self, model, configs, epochs=100):
        n = self.datasets['train']['inputs'].shape[0]
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        model.train()
        for _ in range(epochs):
            inputs = torch.randn(n, self.input_dim, generator=generator)
            labels = torch.randint(0, 2, (n,), generator=generator)
            sensitives = torch.zeros(n, dtype=torch.long)
            order = torch.randperm(n, generator=generator)
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                if idx.numel() < 2:
                    continue
                model, _, _ = self._pretrain_single_iter(
                    model, configs, inputs[idx], labels[idx], sensitives[idx], reg=0.0
                )
        return model
    
    def _inference(self, model, env='test'):
        inputs = torch.from_numpy(self.datasets[env]['inputs']).float().to(self.device)
        labels = torch.from_numpy(self.datasets[env]['labels']).long().to(self.device)
        sensitives = torch.from_numpy(self.datasets[env]['sensitives']).long().to(self.device)
        logits = model(inputs)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1).detach().cpu().numpy()
        # appending
        infer_labels = labels.detach().cpu().numpy()
        infer_sensitives = sensitives.detach().cpu().numpy()
        infer_probs = probs.detach().cpu().numpy()
        infer_preds = preds
        return infer_labels, infer_sensitives, infer_probs, infer_preds

    def _compute_metrics(self, labels, sensitives, probs, preds):
        probs = probs[:, 1]
        # utility
        acc = (labels == preds).astype(float).mean()
        # fairness
        eop = np.abs(probs[(sensitives == 0) * (labels == 1)].astype(float).mean() - probs[(sensitives == 1) * (labels == 1)].astype(float).mean())
        metrics = {'acc': acc, 'eop': round(eop, 4)}
        return metrics

    def run(self, train_df, valid_df, test_df, time_check=False):
        start_time = time.time()
        add_times = 0.0
        self._build_data(train_df, valid_df, test_df)
        self.model, self.configs = self._set_optimization()
        model = self._pretrain(self.model, self.configs, epochs=100)

        # Prepare DataLoader
        train_dataset = TrainDataset(
            self.datasets['train']['inputs'], 
            self.datasets['train']['labels'], 
            self.datasets['train']['sensitives']
        )
        self.train_loader = DataLoader(
            train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True, 
            drop_last=False,
            num_workers=1,
            pin_memory=True
        )

        best_model, best_acc, best_score = None, 0.0, 0.0
        best_epoch = self.epochs
        
        for epoch in range(self.epochs):
            cnt, epoch_loss, reg_loss = 0, 0.0, 0.0
            # train
            model.train()
            for batch_inputs, batch_labels, batch_sensitives in self.train_loader:
                if time_check:
                    model, loss, reg, add_time = self._train_single_iter(model, self.configs, batch_inputs, batch_labels, batch_sensitives, reg=self.reg, time_check=True)
                    add_times += add_time
                else:
                    model, loss, reg = self._train_single_iter(model, self.configs, batch_inputs, batch_labels, batch_sensitives, reg=self.reg)
                cnt += batch_inputs.size(0)
                epoch_loss += loss * batch_inputs.size(0)
                reg_loss += reg * batch_inputs.size(0)
            epoch_loss /= cnt
            reg_loss /= cnt
            # val
            model.eval()
            with torch.no_grad():
                infer_labels, infer_sensitives, infer_probs, infer_preds = self._inference(model, env='val')
            results = self._compute_metrics(infer_labels, infer_sensitives, infer_probs, infer_preds)
            if self.reg > 0.0:
                if results['acc'] - results['eop'] > best_score:
                    best_model = deepcopy(model)
                    best_score = results['acc'] - results['eop']
                    best_epoch = epoch
            else:
                if results['acc'] > best_acc:
                    best_model = deepcopy(model)
                    best_acc = results['acc']
                    best_epoch = epoch

        # test
        best_model.eval()
        with torch.no_grad():
            infer_labels, infer_sensitives, infer_probs, infer_preds = self._inference(best_model, env='test')
        results = self._compute_metrics(infer_labels, infer_sensitives, infer_probs, infer_preds)
        
        end_time = time.time()

        return results, end_time - start_time, add_times


def _load_split(path):
    frame = pd.read_csv(path)
    if 'Unnamed: 0' in frame.columns:
        frame = frame.drop(columns='Unnamed: 0')
    return frame.reset_index(drop=True)


def Runner(args):
    train_df = _load_split('splint_data/German_train.csv')
    valid_df = _load_split('splint_data/German_valid.csv')
    test_df = _load_split('splint_data/German_test.csv')

    temp_reg = args.reg
    # Unfair
    args.reg = 0.0
    unfair_program = Trainer(args)
    unfair_results, _, _ = unfair_program.run(train_df, valid_df, test_df)

    # Fair
    args.reg = temp_reg
    fair_program = Trainer(args)
    fair_results, _, _ = fair_program.run(train_df, valid_df, test_df)

    print('Unfair ->')
    print(f'\t ACC = {unfair_results["acc"]:.4f}')
    print('Fair ->')
    print(f'\t ACC = {fair_results["acc"]:.4f}')
    print(f'\t EOP = {fair_results["eop"]:.4f}')

    print('--------------------------------')
    print('[Info] Check mean learning time for unfair and fair models')
    unfair_time = []
    fair_time = []

    _, fair_time, add_times = fair_program.run(train_df, valid_df, test_df, time_check=True)
    unfair_time = fair_time - add_times
        
    print(f'Unfair median time: {unfair_time:.2f} seconds')
    print(f'Fair median time: {fair_time:.2f} seconds')
    print(f'[Info] computation average time (fair - unfair) / unfair * 100% = {round((fair_time - unfair_time) / unfair_time, 4)*100:.2f}%')
    
