import os
import torch
import tqdm
from sklearn.metrics import roc_auc_score
from ..basic.callback import EarlyStopper
from thop import profile

from ptflops import get_model_complexity_info



class CosTrainer(object):
    def __init__(
        self,
        model,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=None,
        scheduler_fn=None,
        scheduler_params=None,
        n_epoch=10,
        earlystop_patience=10,
        device="cpu",
        gpus=None,
        loss_mode=True,
        model_path="./",
        model_name='',
        dataset='',
    ):
        self.model = model
        self.model_name = model_name
        self.dataset = dataset
        if gpus is None:
            gpus = []
        self.gpus = gpus
        if len(gpus) > 1:
            print('parallel running on these gpus:', gpus)
            self.model = torch.nn.DataParallel(self.model, device_ids=gpus)
        self.device = torch.device(device)
        self.model.to(self.device)
        if optimizer_params is None:
            optimizer_params = {"lr": 1e-3, "weight_decay": 1e-5}
        self.optimizer = optimizer_fn(self.model.parameters(), **optimizer_params)
        self.scheduler = None
        if scheduler_fn is not None:
            self.scheduler = scheduler_fn(self.optimizer, **scheduler_params)
        self.loss_mode = loss_mode
        self.criterion = torch.nn.BCELoss()
        self.evaluate_fn = roc_auc_score
        self.n_epoch = n_epoch
        self.early_stopper = EarlyStopper(patience=earlystop_patience)
        self.model_path = model_path
        self.flops = 0
        self.params = 0
        self.logloss = 0
        self.domain_num_lst = []

    def train_one_epoch(self, data_loader, epoch_num = 5, log_interval=10):
        self.model.train()

        if epoch_num == 0: 
            self.flops, self.params = profile(self.model, inputs=(next(iter(data_loader))[0].to(self.device),))

            print(f"Epoch {epoch_num} - FLOPs: {self.flops / 1e9:.2f} GFLOPs, Params: {self.params / 1e6:.2f} M")
            # print(f"Epoch {epoch_num} - FLOPs: {flops / 1e6:.2f} MFLOPs, Params: {params / 1e3:.2f} K")
            # exit(0)
            # return 0

        total_loss = 0
        tk0=tqdm.tqdm(data_loader, desc="train", smoothing=0, mininterval=1.0)
        domain_num_lst = []
        for i, (x,y) in enumerate(tk0):
            x = x.to(self.device)
            y = y.to(self.device)

            if self.loss_mode:
                y_pred = self.model(x)
                # assert not torch.isnan(y_pred).any(), "Output contains NaN"
                # assert not torch.isinf(y_pred).any(), "Output contains inf"
                # print(f'y_pred: {y_pred}, y: {y}')
                loss = self.criterion(y_pred, y.float())
            else:
                y_pred, other_loss, domain_num = self.model(x)
                # loss = max(epoch_num-2,0) * 0.33 * self.criterion(y_pred, y.float()) + 1 * other_loss
                loss = self.criterion(y_pred, y.float()) + other_loss

                if (i+1)%(10*log_interval)==0:
                    domain_num_lst.append(domain_num)

            # assert not torch.isnan(loss).any(), "Loss contains NaN"
            # assert not torch.isinf(loss).any(), "Loss contains inf"


            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            # self.scheduler.step()
            total_loss += loss.item()

            if (i+1)%log_interval==0:
                tk0.set_postfix(loss=total_loss/log_interval)
                total_loss = 0
            
        # self.logloss = total_loss
        # print(f'when training, epoch: {epoch_num}, domain_num: {domain_num_lst}')

    def fit(self, train_dataloader, val_dataloader=None):
        for epoch in range(self.n_epoch):
            print(f"epoch: {epoch}")
            self.train_one_epoch(train_dataloader, epoch_num=epoch)
            if val_dataloader:
                auc = self.evaluate(self.model, val_dataloader)
                print(f"epoch: {epoch}, val_auc: {auc}")
                if self.early_stopper.stop_training(auc, self.model.state_dict()):
                    print(f'validation: best auc: {self.early_stopper.best_auc}')
                    self.model.load_state_dict(self.early_stopper.best_weights)
                    break
        torch.save(self.model.state_dict(), os.path.join(self.model_path, f"{self.dataset}_{self.model_name}_model.pth"))

    def evaluate(self, model, data_loader):
        model.eval()
        targets = []
        predicts = []
        log_interval = 10
        total_loss = 0
        with torch.no_grad():
            tk0 = tqdm.tqdm(data_loader, desc="valid", smoothing=0, mininterval=1.0)
            domain_num_lst = []
            for i, (x,y) in enumerate(tk0):
                x = x.to(self.device)
                y = y.to(self.device)
                y = y.int()
                if self.loss_mode:
                    y_pred = model(x)
                else:
                    y_pred, _ , domain_num= model(x)

                    if (i+1)%log_interval==0:
                        domain_num_lst.append(domain_num)

                loss = self.criterion(y_pred, y.float())

                total_loss += loss.item()
                if (i+1)%log_interval==0:
                    tk0.set_postfix(loss=total_loss/log_interval)
                    self.logloss = total_loss/log_interval
                    total_loss = 0

                targets.extend(y.cpu().tolist())
                predicts.extend(y_pred.cpu().tolist())
                
            # self.logloss = total_loss/log_interval
            print(f'when validating domain_num: {domain_num_lst}')

            # 检查target中是否包含0和1以外的值
            assert set(targets) == {0, 1}, f"target contains value other than 0 and 1: {set(targets)}"

        return self.evaluate_fn(y_true=targets, y_score=predicts)

    # def predict(self,model, data_loader):
    #     model.eval()
    #     predicts = []
    #     with torch.no_grad():
    #         tk0 = tqdm.tqdm(data_loader, desc="predict", smoothing=0, mininterval=1.0)
    #         for i, (x,y) in enumerate(tk0):
    #             x = x.to(self.device)
    #             y = y.to(self.device)
    #             y_pred = model(x)
    #             predicts.extend(y_pred.cpu().tolist())
    #     return predicts