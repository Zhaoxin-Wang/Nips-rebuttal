import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import copy
import numpy as np
import tqdm
import random
from functools import partial
import torch.nn as nn
import torch.nn.functional as F
from timm.loss import  SoftTargetCrossEntropy
from timm.data import Mixup
from parser_cifar import get_args
from auto_LiRPA.utils import MultiAverageMeter
from utils import *
from torch.autograd import Variable
from pgd import evaluate_pgd, evaluate_CW, evaluate_clean
from auto_LiRPA.utils import logger
from model_5percent_pre import ViT
from transformer_5percent_pre import SelectiveLinear

def freeze_unimportant_neurons(model, important_neurons):
    """
    冻结不在 important_neurons[name] 中的神经元。
    - 针对 Linear 层的输出神经元（即 weight 的行）
    - 不修改 requires_grad，只在 backward 时屏蔽对应梯度
    """

    def make_mask(param, indices):
        """
        根据重要神经元索引生成掩码（True = 可训练）
        """
        mask = torch.zeros_like(param, dtype=torch.bool)
        if param.ndim == 2:
            mask[indices, :] = True  # 输出通道维度
        elif param.ndim == 1:
            mask[indices] = True
        return mask

    for name, param in model.named_parameters():
        # 查找对应层
        if 'bias' in name:
            continue
        if 'weight' in name:
            name = name[:-7]
        if name not in important_neurons:
            print(f"missing layer{name}")
            continue
        indices = important_neurons[name]
        if len(indices) == 0:
            continue

        # 创建掩码
        mask = make_mask(param, indices)

        # 注册梯度 hook（轻量级，不占显存）
        def hook_fn(grad, m=mask):
            if grad is None:
                return None
            return grad * m.float()

        param.register_hook(hook_fn)

def freeze_weight_gradients(model, layer_types=(nn.Linear,)):
    hooks = []
    for module in model.modules():
        if isinstance(module, layer_types):
            module = module.base
            if hasattr(module, 'weight'):
                h = module.weight.register_hook(lambda grad: torch.zeros_like(grad))
                hooks.append(h)
    print(f"已冻结 {len(hooks)} 个层的 weight 梯度。")
    return hooks

def zero_neurons_hook(dead_indices):
    def hook(module, input, output):
        # output 可能是 [B, tokens, D] 或 [B, D]
        output = output.clone()
        output[..., dead_indices] = 0
        return output
    return hook

def transfer_important_weights(selective_linear: 'SelectiveLinear'):
    with torch.no_grad():
        base_w = selective_linear.base.weight      # [out_dim, in_dim]
        extra_w = selective_linear.extra    # [in_dim, sub_dim]

        idx = selective_linear.important_idx.to(base_w.device)
        # 将 base.weight 中对应行复制到 extra.weight 的前 len(idx) 行
        extra_w[:] = base_w[idx]

        # 清零 base.weight 中这些行
        base_w[idx] = 0.0


args = get_args()

args.out_dir = args.out_dir+"_"+args.dataset+"_"+args.model+"_"+args.method+"_warmup"
args.out_dir = args.out_dir +"/seed"+str(args.seed)
if args.ARD:
    args.out_dir = args.out_dir + "_ARD"
if args.PRM:
    args.out_dir = args.out_dir + "_PRM"
if args.scratch:
    args.out_dir = args.out_dir + "_no_pretrained"
if args.load:
    args.out_dir = args.out_dir + "_load"


args.out_dir = args.out_dir + "/weight_decay_{:.6f}/".format(
        args.weight_decay)+ "drop_rate_{:.6f}/".format(args.drop_rate)+"nw_{:.6f}/".format(args.n_w)

print(args.out_dir)
os.makedirs(args.out_dir,exist_ok=True)
logfile = os.path.join(args.out_dir, 'log_{:.4f}.log'.format(args.weight_decay))

file_handler = logging.FileHandler(logfile)
file_handler.setFormatter(logging.Formatter('%(levelname)-8s %(asctime)-12s %(message)s'))
logger.addHandler(file_handler)

logger.info(args)

np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)

resize_size = args.resize
crop_size = args.crop

num_classes = 10

train_loader, test_loader= get_loaders(args)

image_size = args.resize
patch_size = args.patch

device = torch.device("cuda:0")

important_neurons = torch.load("important_robust_neurons_5percent_pgd.pth")

#important_neurons = torch.load("important_tiny_imagenet_robust_neurons_5percent.pth")

model = ViT(
    name=None,
    pretrained=False,
    patches=patch_size,
    dim=768,
    ff_dim=3072,
    num_heads=12,
    num_layers=12,
    attention_dropout_rate=0.1,
    dropout_rate=0.1,
    representation_size=None,
    load_repr_layer=False,
    classifier='token',
    positional_embedding='1d',
    in_channels=3,
    image_size=image_size,
    num_classes=num_classes,
)

logger.info('Model{}'.format(model))
#opt = torch.optim.SGD(model.parameters(), lr=args.lr_max, momentum=args.momentum, weight_decay=args.weight_decay)

for name, param in model.named_parameters():
    if 'base.weight' in name:
        param.requires_grad = False

opt = torch.optim.SGD(model.parameters(), lr=args.lr_max, momentum=args.momentum, weight_decay=args.weight_decay)
#opt = torch.optim.Adam(model.parameters(), lr=args.lr_max, weight_decay=args.weight_decay)

mode = 'dual'  #'clean' / 'dual'

ckpt = torch.load('checkpoints/clean_96_acc_vit.pth', map_location=device)
#ckpt = torch.load('checkpoints/clean_81_tiny_imagenet_vit.pth', map_location=device)
#ckpt = torch.load('When-Adversarial-Training-Meets-Vision-Transformers-main/checkpoints/lora_robust_vit_07_robust.pth', map_location=device) 
#ckpt = torch.load('When-Adversarial-Training-Meets-Vision-Transformers-main/checkpoints/5percent_param_ckpt.pth', map_location=device)

ckpt = {k.replace('module.', ''): v for k, v in ckpt.items()}
ckpt = {k.replace('proj_q.', 'proj_q.base.'): v for k, v in ckpt.items()}
ckpt = {k.replace('proj_k.', 'proj_k.base.'): v for k, v in ckpt.items()}
ckpt = {k.replace('proj_v.', 'proj_v.base.'): v for k, v in ckpt.items()}
ckpt = {k.replace('pwff.fc1.', 'pwff.fc1.base.'): v for k, v in ckpt.items()}
ckpt = {k.replace('pwff.fc2.', 'pwff.fc2.base.'): v for k, v in ckpt.items()}

missing, unexpected = model.load_state_dict(ckpt, strict=False)
print("missing")
print(missing)
print("unexpected")
print(unexpected)


for m in model.modules():
    if isinstance(m, SelectiveLinear):
        transfer_important_weights(m)


#replace_with_selective_linear(model, important_neurons)
model.to(device)

dummy_x = torch.randn(1, 3, image_size, image_size).to(device)
_ = model(dummy_x)

'''
freeze_unimportant_neurons(model.module, important_neurons)
'''

'''
hook_handles = {} 
dead_neurons = torch.load("important_robust_neurons_5percent.pth")
print(dead_neurons)

for name, module in model.named_modules():
    if ('attn.' in name and 'drop' not in name) or 'pwff.' in name:
        name = name[7:]
        if name in dead_neurons:
            handle = module.register_forward_hook(
                zero_neurons_hook(dead_neurons[name])
            )
            hook_handles[name] = handle
            print(f"Hook registered on {name}, zeroing {len(dead_neurons[name])} neurons.")
        else:
            print(f"missing layer {name}")
args.epochs = 5
args.lr_max = 1e-5
'''
is_load = 0  #start_epoch

if mode == 'clean':
    __ = 1

elif mode == 'dual':
    if is_load != 0:
        checkpoint = torch.load('log_cifar_vit_base_patch16_224_pgd_warmup/seed456_load/weight_decay_0.000100/drop_rate_1.000000/nw_20.000000/checkpoint_30', map_location=device) 
        model.load_state_dict(checkpoint[f'state_dict{checkpoint["epoch"]}'], strict = True)
        opt.load_state_dict(checkpoint['opt'])



for name, param in model.named_parameters():
    if param.requires_grad:
        print(name, param.shape)

model.train()

def evaluate_natural(args, model, test_loader, verbose=False):
    model.eval()
    with torch.no_grad():
        meter = MultiAverageMeter()
        test_loss = test_acc = test_n = 0
        def test_step(step, X_batch, y_batch):
            X, y = X_batch.cuda(), y_batch.cuda()
            output = model(X)
            loss = F.cross_entropy(output, y)
            meter.update('test_loss', loss.item(), y.size(0))
            meter.update('test_acc', (output.max(1)[1] == y).float().mean(), y.size(0))
        for step, (X_batch, y_batch) in enumerate(test_loader):
            test_step(step, X_batch, y_batch)
        logger.info('Evaluation {}'.format(meter))

def train_adv(args, model, ds_train, ds_test, logger):
    mu = torch.tensor(imagenet_mean).view(3, 1, 1).cuda()
    std = torch.tensor(imagenet_std).view(3, 1, 1).cuda()

    upper_limit = ((1 - mu) / std).cuda()
    lower_limit = ((0 - mu) / std).cuda()

    epsilon_base = (args.epsilon / 255.) / std
    alpha = (args.alpha / 255.) / std

    train_loader, test_loader = ds_train, ds_test

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    mixup_active = False
    if mixup_active :
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.labelsmoothvalue, num_classes=10)

    if mixup_active:
        criterion = SoftTargetCrossEntropy()
    else:
        if mode == 'clean':
            criterion = nn.CrossEntropyLoss()
        elif mode == 'dual':
            base_criterion = nn.CrossEntropyLoss()
            criterion = base_criterion

    steps_per_epoch = len(train_loader)

    if args.delta_init == 'previous':
        delta = torch.zeros(args.batch_size, 3, image_size, image_size).cuda()
    lr_steps = args.epochs * steps_per_epoch

    def lr_schedule(t):
        if t< args.epochs-5:
            return args.lr_max*1
        elif t<args.epochs-2:
            return args.lr_max*0.1
        else:
            return args.lr_max*0.01
    
    
    def grad_clip_schedule(t):
        if t< 20:
            return args.grad_clip
        else:
            return args.grad_clip
    

    epoch_s = int(is_load)
    evaluate_natural(args, model, test_loader, verbose=False)
    for epoch in tqdm.tqdm(range(epoch_s + 1, args.epochs + 1)):
        train_loss = 0
        train_acc = 0
        train_n = 0

        def train_step(X, y,t,mixup_fn):
            model.train()
            # drop_calculation
            def attn_drop_mask_grad(module, grad_in, grad_out, drop_rate):
                new = np.random.rand()
                if new > drop_rate:
                    gamma = 0
                else:
                    gamma = 1
                if len(grad_in) == 1:
                    mask = torch.ones_like(grad_in[0]) * gamma
                    return (mask * grad_in[0][:],)
                else:
                    mask = torch.ones_like(grad_in[0]) * gamma
                    mask_1 = torch.ones_like(grad_in[1]) * gamma
                    return (mask * grad_in[0][:], mask_1 * grad_in[1][:])
            if t < args.n_w:
                drop_rate = t / args.n_w * args.drop_rate
            else:
                drop_rate = args.drop_rate
            drop_hook_func = partial(attn_drop_mask_grad, drop_rate=drop_rate)
            model.eval()
            handle_list = list()
            if args.model in ["vit_base_patch16_224", "vit_base_patch16_224_in21k", "vit_small_patch16_224"]:
                if args.ARD:
                    from model_for_cifar.vit import Block
                    for name, module in model.named_modules():
                        if isinstance(module, Block):
                            handle_list.append(module.drop.register_backward_hook(drop_hook_func))

            model.train()
            X = X.cuda()
            y = y.cuda()
            if mixup_fn is not None:
                X, y = mixup_fn(X, y)
            def pgd_attack():
                model.eval()
                epsilon = epsilon_base.cuda()
                delta = torch.zeros_like(X).cuda()
                if args.delta_init == 'random':
                    for i in range(len(epsilon)):
                        delta[:, i, :, :].uniform_(-epsilon[i][0][0].item(), epsilon[i][0][0].item())
                    delta.data = clamp(delta, lower_limit - X, upper_limit - X)
                delta.requires_grad = True
                for _ in range(args.attack_iters):
                    # patch drop
                    add_noise_mask = torch.ones_like(X)
                    grid_num_axis = int(args.resize / args.patch)
                    max_num_patch = grid_num_axis * grid_num_axis
                    ids = [i for i in range(max_num_patch)]
                    random.shuffle(ids)
                    num_patch = int(max_num_patch * (1 - drop_rate))
                    if num_patch !=0:
                        ids = np.array(ids[:num_patch])
                        rows, cols = ids // grid_num_axis, ids % grid_num_axis
                        for r, c in zip(rows, cols):
                            add_noise_mask[:, :, r * args.patch:(r + 1) * args.patch,
                            c * args.patch:(c + 1) * args.patch] = 0
                    if args.PRM:
                        delta = delta * add_noise_mask
                    output = model(X + delta)
                    loss = base_criterion(output, y)
                    grad = torch.autograd.grad(loss, delta)[0].detach()
                    delta.data = clamp(delta + alpha * torch.sign(grad), -epsilon, epsilon)
                    delta.data = clamp(delta, lower_limit - X, upper_limit - X)
                delta = delta.detach()
                model.train()
                if len(handle_list) != 0:
                    for handle in handle_list:
                        handle.remove()
                return delta
            delta = pgd_attack()
            X_adv = X + delta
            clean_output = model(X)
            output = model(X_adv)
            #init_output = init_model(X)
            
            #---------gd-----------
            #def loss_main_fn(logits, y):
            #   return torch.nn.functional.cross_entropy(logits, y)

            #def loss_aux_fn(logits, y):
            #    return torch.nn.functional.cross_entropy(logits, y)

            #dbgdt = DBGDTrainer(model, opt, loss_main_fn, loss_aux_fn, g_hat=0.0)
            #output, loss = dbgdt.step(X, y, X_adv, y)  # 默认 x_f=y_f 与 x_g=y_g 相同
            #----------gd--------
            
            #--------trades------
            #output = model(X_adv)
            #clean_output = model(X)
            #batch_size = len(X)
            #criterion_kl = nn.KLDivLoss(size_average=False)
            #loss_natural = criterion(clean_output,y)
            #loss_robust = (1.0 / batch_size) * criterion_kl(F.log_softmax(output, dim=1),
            #                                    F.softmax(clean_output, dim=1))
            #loss = loss_natural + 1.0 * loss_robust
            
            #-----------previous--------
            if t<20:
                loss = criterion(output, y) 

            else:
                #reg_loss1 = reg_criterion(cur_logits = clean_output, init_logits = init_output)
                #reg_grad_loss = reg_grad(model, X_adv, y)
                #loss = 0.8 * criterion(output,y) + reg_loss1 + reg_grad_loss
                loss = criterion(output, y)

            opt.zero_grad()
            (loss / args.accum_steps).backward()

            '''
            for name, param in model.named_parameters():
                if param.grad is not None:
                    if "weight" in name:
                        # 每一行是输出神经元梯度 w.r.t. 每个输入权重
                        grad_per_neuron = param.grad
                        for i, neuron_grad in enumerate(grad_per_neuron):
                            print(f"{name} - neuron {i} grad: {neuron_grad}")
                    elif "bias" in name:
                        # 每个输出神经元的偏置梯度
                        for i, grad in enumerate(param.grad):
                            print(f"{name} - neuron {i} bias grad: {grad}")
            '''

            if args.method == 'pgd':
                if torch.is_tensor(output):
                    acc = (output.max(1)[1] == y).float().mean()
                else:
                    acc = (clean_output.max(1)[1] == y).float().mean()
            
            return loss, acc,y

        for step, (X, y) in enumerate(train_loader):
            batch_size = args.batch_size // args.accum_steps
            epoch_now = epoch - 1 + (step + 1) / len(train_loader)
            for t in range(args.accum_steps):
                X_ = X[t * batch_size:(t+1) * batch_size].cuda()  # .permute(0, 3, 1, 2)
                y_ = y[t * batch_size:(t+1) * batch_size].cuda()  # .max(dim=-1).indices
                if len(X_) == 0:
                    break
                loss, acc,y = train_step(X_,y_,epoch_now,mixup_fn)
                train_loss += loss.item() * y_.size(0)
                train_acc += acc.item() * y_.size(0)
                train_n += y_.size(0)
            grad_clip = args.grad_clip
            gc = grad_clip_schedule(epoch_now)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gc)
            opt.step()
            opt.zero_grad()

            if (step + 1) % args.log_interval == 0 or step + 1 == steps_per_epoch:
                logger.info('Training epoch {} step {}/{}, lr {:.4f} loss {:.4f} acc {:.4f}%'.format(
                    epoch, step + 1, len(train_loader),
                    opt.param_groups[0]['lr'],
                           train_loss / train_n, train_acc / train_n * 100
                ))
            lr = lr_schedule(epoch_now)
            opt.param_groups[0].update(lr=lr)
        path = os.path.join(args.out_dir, 'checkpoint_{}'.format(epoch))
        if args.test:
            if epoch %1 == 0:
                with open(os.path.join(args.out_dir, 'test_PGD20.txt'),'a') as new:
                    args.eval_iters = 20
                    args.eval_restarts = 1
                    pgd_loss, pgd_acc = evaluate_pgd(args, model, test_loader)
                    logger.info('test_PGD20 : loss {:.4f} acc {:.4f}%'.format(pgd_loss, pgd_acc*100))
                    new.write('{:.4f}   {:.4f}\n'.format(pgd_loss, pgd_acc))
                with open(os.path.join(args.out_dir, 'test_acc.txt'), 'a') as new:
                    meter_test = evaluate_natural(args, model, test_loader, verbose=False)
                    new.write('{}\n'.format(meter_test))
            
            clean_test_loss, clean_test_acc = evaluate_clean(model, test_loader)
            print(f"Epoch {epoch+1}/{args.epochs} | "
                f"Clean Test Loss: {clean_test_loss:.4f}, Clean Test Acc: {clean_test_acc*100:.2f}%")

        if epoch % 5 == 0:
            torch.save({f'state_dict{epoch}': model.state_dict(), 'epoch': epoch, 'opt': opt.state_dict()}, path)
            logger.info('Checkpoint saved to {}'.format(path))
        if epoch == 40:
            torch.save(model.state_dict(), "full_robust_vit.pth")

train_adv(args, model, train_loader, test_loader, logger)

args.eval_iters = 20
logger.info(args.out_dir)
print(args.out_dir)

#remove handles
try:
    for name, hook in hook_handles.items():
        hook.remove()
except NameError:
    print("未设置前向hook")

evaluate_natural(args, model, test_loader, verbose=False)

cw_loss, cw_acc = evaluate_CW(args, model, test_loader)
logger.info('cw20 : loss {:.4f} acc {:.4f}'.format(cw_loss, cw_acc))

pgd_loss, pgd_acc = evaluate_pgd(args, model, test_loader)
logger.info('PGD20 : loss {:.4f} acc {:.4f}'.format(pgd_loss, pgd_acc))


args.eval_iters = 100
pgd_loss, pgd_acc = evaluate_pgd(args, model, test_loader)
logger.info('PGD100 : loss {:.4f} acc {:.4f}'.format(pgd_loss, pgd_acc))