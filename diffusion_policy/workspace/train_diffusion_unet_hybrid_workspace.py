if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import os
import hydra
import torch
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
import shutil
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.policy.diffusion_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
from diffusion_policy.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy.model.diffusion.ema_model import EMAModel
from diffusion_policy.model.common.lr_scheduler import get_scheduler

OmegaConf.register_new_resolver("eval", eval, replace=True)

class TrainDiffusionUnetHybridWorkspace(BaseWorkspace):
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

        # set seed
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # configure model
        self.model: DiffusionUnetHybridImagePolicy = hydra.utils.instantiate(cfg.policy)

        self.ema_model: DiffusionUnetHybridImagePolicy = None
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)




        training_mode = cfg.policy.get('training_mode', 'joint')
        # 准备优化器的参数列表
        if training_mode == 'vae':
            print("🚀 Mode: Stage 1 - Training VAE Only")
            # 1. 只优化 VAE 参数
            params_to_optimize = self.model.vae.parameters()
            
        elif training_mode == 'diffusion':
            print("🚀 Mode: Stage 2 - Training Diffusion Only")
            # 1. 加载预训练的 VAE 权重
            # 记得在 config yaml 的 training 下加上 pretrained_vae_path
            vae_path = cfg.training.get('pretrained_vae_path', None)
            if vae_path is not None and os.path.exists(vae_path):
                print(f"Loading Pretrained VAE from: {vae_path}")
                device = torch.device(cfg.training.device)
                vae_state_dict = torch.load(vae_path, map_location=device)
                self.model.vae.load_state_dict(vae_state_dict)
            else:
                raise ValueError(f"Stage 2 需要提供有效的 pretrained_vae_path! 当前路径: {vae_path}")

            # 2. 冻结 VAE
            self.model.vae.eval()
            self.model.vae.requires_grad_(False)
            
            # 3. 只优化 Diffusion UNet 和 Obs Encoder (如果有的话)
            # 注意：根据你的模型结构，obs_encoder 可能在 model 里也可能独立
            params_to_optimize = list(self.model.model.parameters()) 
            if hasattr(self.model, 'obs_encoder'):
                 params_to_optimize += list(self.model.obs_encoder.parameters())

        else: # 'joint' 模式 (原逻辑)
            params_to_optimize = self.model.parameters()

        # 配置优化器
        self.optimizer = hydra.utils.instantiate(
            cfg.optimizer, params=params_to_optimize
        )




        # configure training state
        self.global_step = 0
        self.epoch = 0

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        # resume training
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                print(f"Resuming from checkpoint {lastest_ckpt_path}")
                self.load_checkpoint(path=lastest_ckpt_path)

        # configure dataset
        dataset: BaseImageDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseImageDataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()

        # configure validation dataset
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        # configure lr scheduler
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs) \
                    // cfg.training.gradient_accumulate_every,
            # pytorch assumes stepping LRScheduler every epoch
            # however huggingface diffusers steps it every batch
            last_epoch=self.global_step-1
        )

        # configure ema
        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(
                cfg.ema,
                model=self.ema_model)

        # configure env
        env_runner: BaseImageRunner
        env_runner = hydra.utils.instantiate(
            cfg.task.env_runner,
            output_dir=self.output_dir)
        assert isinstance(env_runner, BaseImageRunner)

        # configure logging
        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging
        )
        wandb.config.update(
            {
                "output_dir": self.output_dir,
            }
        )

        # configure checkpoint
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )

        # device transfer
        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)

        # save batch for sampling
        train_sampling_batch = None

        if cfg.training.debug:
            cfg.training.num_epochs = 2
            cfg.training.max_train_steps = 3
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 1
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1

        # training loop
        log_path = os.path.join(self.output_dir, 'logs.json.txt')
        with JsonLogger(log_path) as json_logger:
            for local_epoch_idx in range(cfg.training.num_epochs):
                step_log = dict()
                # ========= train for this epoch ==========
                train_losses = list()
                #TODO
                # val_losses = list()
                with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}", 
                        leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        # device transfer
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        if train_sampling_batch is None:
                            train_sampling_batch = batch

                        # compute loss
                        # raw_loss = self.model.compute_loss(batch)[0]
                        raw_loss, diff_loss, vae_recon_loss, kld_loss = self.model.compute_loss(batch)
                        loss = raw_loss / cfg.training.gradient_accumulate_every
                        loss.backward()

                        # step optimizer
                        if self.global_step % cfg.training.gradient_accumulate_every == 0:
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            lr_scheduler.step()
                        
                        # update ema
                        if cfg.training.use_ema:
                            ema.step(self.model)

                        # logging
                        raw_loss_cpu = raw_loss.item()

                        # TODO
                        diff_loss_cpu = diff_loss.item()
                        vae_recon_loss_cpu = vae_recon_loss.item()
                        kld_loss_cpu = kld_loss.item()

                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                        train_losses.append(raw_loss_cpu)
                        #TODO
                        # val_losses.append(vae_recon_loss_cpu)
                        step_log = {
                            'train_loss': raw_loss_cpu,
                            'diff_loss': diff_loss_cpu,
                            'vae_recon_loss': vae_recon_loss_cpu,
                            'kld_loss': kld_loss_cpu,
                            'global_step': self.global_step,
                            'epoch': self.epoch,
                            'lr': lr_scheduler.get_last_lr()[0]
                        }

                        is_last_batch = (batch_idx == (len(train_dataloader)-1))
                        if not is_last_batch:
                            # log of last step is combined with validation and rollout
                            wandb_run.log(step_log, step=self.global_step)
                            json_logger.log(step_log)
                            self.global_step += 1

                        if (cfg.training.max_train_steps is not None) \
                            and batch_idx >= (cfg.training.max_train_steps-1):
                            break

                # at the end of each epoch
                # replace train_loss with epoch average
                train_loss = np.mean(train_losses)
                step_log['train_loss'] = train_loss


                # run validation
                if (self.epoch % cfg.training.val_every) == 0:
                    with torch.no_grad():
                        val_losses = list()
                        # 【新增 1】初始化一个列表存 VAE 重构误差
                        val_vae_recon_losses = list() 
                        
                        with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}", 
                                leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                            for batch_idx, batch in enumerate(tepoch):
                                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                                
                                # 【修改 2】解包 compute_loss 返回的四个值
                                # 对应 policy.py 修改后的 return: loss, diff_loss, vae_recon_loss, kld_loss
                                full_loss_tuple = self.model.compute_loss(batch)
                                loss = full_loss_tuple[0] # 总 Loss
                                vae_recon_loss = full_loss_tuple[2] # VAE 重构 Loss
                                
                                val_losses.append(loss)
                                # 【新增 3】记录重构 Loss
                                val_vae_recon_losses.append(vae_recon_loss)
                                
                                if (cfg.training.max_val_steps is not None) \
                                    and batch_idx >= (cfg.training.max_val_steps-1):
                                    break
                        
                        if len(val_losses) > 0:
                            # 记录总 Loss
                            val_loss = torch.mean(torch.tensor(val_losses)).item()
                            step_log['val_loss'] = val_loss
                            
                            # 【新增 4】计算并记录 VAE 重构 Loss 到 step_log
                            val_vae_recon_mean = torch.mean(torch.tensor(val_vae_recon_losses)).item()
                            step_log['val_vae_recon_loss'] = val_vae_recon_mean

                # TODO
                current_mode = cfg.policy.get('training_mode', 'joint')
                if current_mode != 'vae':

                    # TODO
                    policy = self.model
                    if cfg.training.use_ema:
                        policy = self.ema_model
                    policy.eval()

                    # run rollout
                    if (self.epoch % cfg.training.rollout_every) == 0:
                        runner_log = env_runner.run(policy)
                        # log all
                        step_log.update(runner_log)

                    # run validation
                    if (self.epoch % cfg.training.val_every) == 0:
                        with torch.no_grad():
                            val_losses = list()
                            with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}", 
                                    leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                                for batch_idx, batch in enumerate(tepoch):
                                    batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                                    loss = self.model.compute_loss(batch)[0]
                                    val_losses.append(loss)
                                    if (cfg.training.max_val_steps is not None) \
                                        and batch_idx >= (cfg.training.max_val_steps-1):
                                        break
                            if len(val_losses) > 0:
                                val_loss = torch.mean(torch.tensor(val_losses)).item()
                                # log epoch average validation loss
                                step_log['val_loss'] = val_loss

                    # run diffusion sampling on a training batch
                    if (self.epoch % cfg.training.sample_every) == 0:
                        with torch.no_grad():
                            # sample trajectory from training set, and evaluate difference
                            batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                            obs_dict = batch['obs']
                            gt_action = batch['action']
                            
                            result = policy.predict_action(obs_dict)
                            pred_action = result['action_pred']
                            mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                            step_log['train_action_mse_error'] = mse.item()
                            del batch
                            del obs_dict
                            del gt_action
                            del result
                            del pred_action
                            del mse
                    
                    # checkpoint
                    if (self.epoch % cfg.training.checkpoint_every) == 0:
                        # checkpointing
                        if cfg.checkpoint.save_last_ckpt:
                            self.save_checkpoint()
                        if cfg.checkpoint.save_last_snapshot:
                            self.save_snapshot()

                        # sanitize metric names
                        metric_dict = dict()
                        for key, value in step_log.items():
                            new_key = key.replace('/', '_')
                            metric_dict[new_key] = value
                        
                        # We can't copy the last checkpoint here
                        # since save_checkpoint uses threads.
                        # therefore at this point the file might have been empty!
                        topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)

                        if topk_ckpt_path is not None:
                            self.save_checkpoint(path=topk_ckpt_path)
                    
                    # ========= eval end for this epoch ==========
                    policy.train()



                # ========= 【核心修改：添加 VAE 保存逻辑】 ==========
                # 这段代码放在 eval 结束后，利用刚刚算出来的 step_log
                
                # 获取当前模式
                # current_mode = cfg.policy.get('training_mode', 'joint')
                
                if current_mode == 'vae':
                    # 从日志里取刚刚算出来的重构误差
                    current_recon = step_log.get('val_vae_recon_loss', float('inf'))
                    
                    # 初始化 best_vae_loss (如果是第一次运行)
                    if not hasattr(self, 'best_vae_loss'):
                        self.best_vae_loss = float('inf')
                    
                    # 如果创新高（其实是创新低），就保存
                    if current_recon < self.best_vae_loss:
                        self.best_vae_loss = current_recon
                        
                        # 保存路径: output_dir/checkpoints/best_vae.pth
                        save_path = os.path.join(self.output_dir, 'checkpoints', 'best_vae.pth')
                        
                        print(f"🔥 [Epoch {self.epoch}] VAE Recon Loss 降至 {current_recon:.6f}! 保存模型 -> {save_path}")
                        
                        # 确保 checkpoints 文件夹存在
                        os.makedirs(os.path.dirname(save_path), exist_ok=True)
                        
                        # 只保存 VAE 的参数！
                        # 注意：如果是 EMA 模式，可能想保存 self.ema_model.vae
                        save_model = self.ema_model.vae if cfg.training.use_ema else self.model.vae
                        torch.save(save_model.state_dict(), save_path)



                # TODO
                # current_mode = cfg.policy.get('training_mode', 'joint')
                # if current_mode != 'vae':
                #     # ========= eval end for this epoch ==========
                #     policy.train()

                # end of epoch
                # log of last step is combined with validation and rollout
                wandb_run.log(step_log, step=self.global_step)
                json_logger.log(step_log)
                self.global_step += 1
                self.epoch += 1

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
    config_name=pathlib.Path(__file__).stem)
def main(cfg):
    workspace = TrainDiffusionUnetHybridWorkspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
