import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import math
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
from model import ViT
from collections import defaultdict
from autoattack import AutoAttack

def evaluate_aa(args, model,log_path,aa_batch=128):
    if args.dataset=="cifar" or args.dataset== 'cifar100':
        test_transform_nonorm = transforms.Compose([
            transforms.ToTensor()
        ])
        test_dataset_nonorm = datasets.CIFAR10(
        args.data_dir, train=False, transform=test_transform_nonorm, download=True)
    if args.dataset=="imagenette" or args.dataset=="imagenet" :
        test_transform_nonorm = transforms.Compose([
            transforms.Resize([args.resize, args.resize]),
            transforms.ToTensor()
        ])
        test_dataset_nonorm = datasets.ImageFolder(args.data_dir+"val/",test_transform_nonorm)
    test_loader_nonorm = torch.utils.data.DataLoader(
        dataset=test_dataset_nonorm,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=4,
    )
    model.eval()
    l = [x for (x, y) in test_loader_nonorm]
    x_test = torch.cat(l, 0)
    l = [y for (x, y) in test_loader_nonorm]
    y_test = torch.cat(l, 0)
    class normalize_model():
        def __init__(self, model):
            self.model_test = model
        def __call__(self, x):
            x_norm = normalize(args, x)
            return self.model_test(x_norm)
    new_model = normalize_model(model)
    epsilon = args.epsilon / 255.
    adversary = AutoAttack(new_model, norm='Linf', eps=epsilon, version='standard',log_path=log_path)
    X_adv = adversary.run_standard_evaluation(x_test, y_test, bs=aa_batch)
    


'''
class ConsistentActivationTracker:

    def __init__(self, save_path="consistent_sensitive.txt", tolerance_n=0):
        self.save_path = save_path
        self.tolerance_n = tolerance_n
        self.reset_epoch()
        self.global_sensitive = None   # 记录跨 epoch 交集

    def reset_epoch(self):
        self.batch_records = defaultdict(list)  # 每层存每个batch的结果

    def hook_fn(self, name):
        def fn(module, input, output):
            with torch.no_grad():

                act = output.detach()

                # [B,T,D] -> [N,D]
                if act.dim() == 3:
                    act = act.view(-1, act.shape[-1])
                elif act.dim() == 2:
                    pass
                else:
                    return

                # 每个 neuron 在该 batch 的 mean activation
                neuron_mean = act.mean(dim=0)   # [D]

                # 该 batch 全层均值
                layer_mean = neuron_mean.mean()

                # 是否大于该 batch 均值
                is_active = neuron_mean > layer_mean  # [D] bool

                self.batch_records[name].append(is_active.cpu())

        return fn

    def report_epoch(self, epoch):

        lines = []
        lines.append(f"\n===== Epoch {epoch} =====\n")

        epoch_sensitive_dict = {}

        for name in self.batch_records:

            # [num_batches, D]
            batch_tensor = torch.stack(self.batch_records[name], dim=0)

            num_batches, D = batch_tensor.shape

            # 统计每个 neuron 有多少次 <= mean
            fail_count = (~batch_tensor).sum(dim=0)  # [D]

            # 敏感判定
            sensitive_mask = fail_count <= self.tolerance_n

            sensitive_indices = torch.where(sensitive_mask)[0].tolist()

            ratio = len(sensitive_indices) / D

            lines.append(
                f"{name}: {len(sensitive_indices)}/{D} "
                f"({ratio:.4f}) sensitive neurons\n"
            )

            lines.append(f"indices: {sensitive_indices}\n")

            epoch_sensitive_dict[name] = set(sensitive_indices)

            # 更新全局敏感集合（取交集）
            if self.global_sensitive is None:
                self.global_sensitive = {name: set(sensitive_indices)}
            else:
                if name in self.global_sensitive:
                    self.global_sensitive[name] &= set(sensitive_indices)
                else:
                    self.global_sensitive[name] = set(sensitive_indices)

        with open(self.save_path, "a") as f:
            f.writelines(lines)

        self.reset_epoch()

    def report_global(self):

        lines = []
        lines.append("\n===== Globally Sensitive Neurons =====\n")

        for name in self.global_sensitive:
            indices = list(self.global_sensitive[name])
            lines.append(
                f"{name}: {len(indices)} neurons\n"
            )
            lines.append(f"indices: {indices}\n")

        with open(self.save_path, "a") as f:
            f.writelines(lines)

'''

class ConsistentGradientTracker:
    def __init__(self, model, save_path="consistent_neural_gradient.txt", tolerance_n=0):
        self.save_path = save_path
        self.tolerance_n = tolerance_n
        self.batch_records = defaultdict(list)  # 按 layer 存每个 batch 的 neuron mask
        self.global_sensitive = None

        self.register_hooks(model)

    def reset_epoch(self):
        self.batch_records = defaultdict(list)

    def register_hooks(self, model):
        for name, param in model.named_parameters():
            # 只记录指定参数
            if not (
                "pwff.fc1.weight" in name
                or "pwff.fc2.weight" in name
                or "attn.proj_" in name
            ):
                continue
            if not param.requires_grad:
                continue

            def hook_fn(grad, name=name):
                with torch.no_grad():
                    if grad.ndim == 2:
                        # 按列向量视为 neuron
                        neuron_norm = grad.abs().mean(dim=0)
                    elif grad.ndim == 1:
                        # bias 或 1D 参数当作单个 neuron
                        neuron_norm = grad.abs()
                    else:
                        raise ValueError(f"Unexpected grad shape {grad.shape} for {name}")

                    layer_mean = neuron_norm.mean()
                    is_large = neuron_norm > layer_mean
                    self.batch_records[name].append(is_large.cpu())
                return grad

            param.register_hook(hook_fn)

    def report_epoch(self, epoch):
        lines = [f"\n===== Epoch {epoch} =====\n"]
        epoch_sensitive_dict = {}

        for name, batch_masks in self.batch_records.items():
            batch_tensor = torch.stack(batch_masks, dim=0)  # shape: [num_batches, num_neurons] 或 [num_batches]

            # 判断维度
            if batch_tensor.ndim == 1:
                # 只有一个 neuron
                fail_count = (~batch_tensor).sum().item()
                sensitive_mask = fail_count <= self.tolerance_n
                sensitive_indices = [0] if sensitive_mask else []
                ratio = 1.0 if sensitive_mask else 0.0
                total_neurons = 1
            else:
                # 多个 neuron
                fail_count = (~batch_tensor).sum(dim=0)  # 每个 neuron 的 fail count
                sensitive_mask = fail_count <= self.tolerance_n
                sensitive_indices = torch.where(sensitive_mask)[0].tolist()
                total_neurons = batch_tensor.shape[1]
                ratio = len(sensitive_indices) / total_neurons

            lines.append(
                f"{name}: {len(sensitive_indices)}/{total_neurons} "
                f"({ratio:.4f}) consistently large-gradient neurons\n"
            )
            epoch_sensitive_dict[name] = set(sensitive_indices)

            if self.global_sensitive is None:
                self.global_sensitive = {name: set(sensitive_indices)}
            else:
                if name in self.global_sensitive:
                    self.global_sensitive[name] &= set(sensitive_indices)
                else:
                    self.global_sensitive[name] = set(sensitive_indices)

        with open(self.save_path, "a") as f:
            f.writelines(lines)

        self.reset_epoch()


    def report_global(self):
        lines = ["\n===== Globally Consistent Large-Gradient Neurons =====\n"]
        for name, indices in self.global_sensitive.items():
            lines.append(f"{name}: {len(indices)} neurons\n")
        with open(self.save_path, "a") as f:
            f.writelines(lines)



def freeze_unimportant_neurons(model, important_neurons):
    def make_mask(param, indices):
        #mask = torch.zeros_like(param, dtype=torch.bool)
        mask = torch.ones_like(param, dtype=torch.bool)
        if param.ndim == 2:
            #mask[indices, :] = True 
            mask[indices, :] = False
        elif param.ndim == 1:
            #mask[indices] = True
            mask[indices] = False
        return mask

    for name, param in model.named_parameters():
        if 'bias' in name:
            continue
        if 'weight' in name:
            name = name[:-7]
        if name not in important_neurons:
            continue
        indices = important_neurons[name]
        if len(indices) == 0:
            continue

        mask = make_mask(param, indices)

        def hook_fn(grad, m=mask):
            if grad is None:
                return None
            return grad * m.float()

        param.register_hook(hook_fn)


def freeze_random_neurons(model, freeze_ratio, important_neurons):


    target_layers = set(important_neurons.keys())

    def make_mask(param, indices):
        mask = torch.ones_like(param, dtype=torch.bool)
        if param.ndim == 2:
            mask[indices, :] = False
        elif param.ndim == 1:
            mask[indices] = False
        return mask

    for name, param in model.named_parameters():
        if 'bias' in name:
            continue

        if 'weight' in name:
            base_name = name[:-7]
        else:
            base_name = name

        if base_name not in target_layers:
            continue

        if param.ndim == 2:
            num_neurons = param.shape[0]
        elif param.ndim == 1:
            num_neurons = param.shape[0]
        else:
            continue

        num_freeze = int(num_neurons * freeze_ratio)
        if num_freeze == 0:
            continue

        indices = torch.randperm(num_neurons, device=param.device)[:num_freeze]

        mask = make_mask(param, indices)

        def hook_fn(grad, m=mask):
            if grad is None:
                return None
            return grad * m.float()

        param.register_hook(hook_fn)

def zero_neurons_hook(dead_indices):
    def hook(module, input, output):
        output = output.clone()
        output[..., dead_indices] = 0
        return output
    return hook

args = get_args()

args.out_dir = args.out_dir+"_"+args.dataset+"_"+args.model+"_"+args.method+"_warmup_"+"finalglobal"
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

device = torch.device("cuda")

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
).to(device)
#model = nn.DataParallel(model)



'''
tracker = ConsistentActivationTracker(tolerance_n=0)
for name, module in model.named_modules():
    if "pwff.fc1.weight" in name or "pwff.fc2.weight" in name or "attn.proj_" in name: 
        module.register_forward_hook(tracker.hook_fn(name))
'''

tracker = ConsistentGradientTracker(model, tolerance_n=0)


logger.info('Model{}'.format(model))
opt = torch.optim.SGD(model.parameters(), lr=args.lr_max, momentum=args.momentum, weight_decay=args.weight_decay)

ckpt = torch.load('checkpoints/clean_96_acc_vit.pth', map_location=device)
ckpt = {k.replace('module.', ''): v for k, v in ckpt.items()}

model.load_state_dict(ckpt, strict=False)

#important_neurons = torch.load("important_robust_neurons.pth")
important_neurons = torch.load("important_robust_neurons_global_norm.pth")

freeze_unimportant_neurons(model, important_neurons)
#freeze_random_neurons(model, 0.95, important_neurons)

for name, param in model.named_parameters():
    #if 'proj.' in name:
    #    param.requires_grad = False
    #if 'attn' in name:
    #    param.requires_grad = False
#    if 'pwff' not in name:
#        param.requires_grad = False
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

grad_accumulator = {}

for name, param in model.named_parameters():
    if param.requires_grad:
        grad_accumulator[name] = torch.zeros_like(param.data)

def train_adv(args, model, ds_train, ds_test, logger):
    mu = torch.tensor(cifar10_mean).view(3, 1, 1).cuda()
    std = torch.tensor(cifar10_std).view(3, 1, 1).cuda()

    upper_limit = ((1 - mu) / std).cuda()
    lower_limit = ((0 - mu) / std).cuda()

    epsilon_base = (args.epsilon / 255.) / std
    alpha = (args.alpha / 255.) / std

    train_loader, test_loader = ds_train, ds_test

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active :
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.labelsmoothvalue, num_classes=10)

    if mixup_active:
        criterion = SoftTargetCrossEntropy()
    else:
        criterion = nn.CrossEntropyLoss()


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
    

    evaluate_natural(args, model, test_loader, verbose=False)
    for epoch in tqdm.tqdm(range(1, args.epochs + 1)):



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
                    loss = criterion(output, y)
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

            if args.method == 'AT':
                loss = criterion(output, y) 

            elif args.method == 'TRADES':
                output = model(X_adv)
                clean_output = model(X)
                batch_size = len(X)
                criterion_kl = nn.KLDivLoss(size_average=False)
                loss_natural = criterion(clean_output,y)
                loss_robust = (1.0 / batch_size) * criterion_kl(F.log_softmax(output, dim=1),
                                                    F.softmax(clean_output, dim=1))
                loss = loss_natural + 1.0 * loss_robust
            
            elif args.method == 'MART':
                beta = args.beta
                adv_probs = F.softmax(output, dim=1)
                nat_probs = F.softmax(clean_output, dim=1)
                loss_adv = criterion(output, y)
                true_probs = nat_probs.gather(1, y.unsqueeze(1)).squeeze()
                loss_robust = torch.mean(
                    (1 - true_probs) *
                    F.kl_div(torch.log(adv_probs + 1e-12), nat_probs, reduction='none').sum(1)
                )
                loss = loss_adv + beta * loss_robust

            else:
                print("method not found")

            opt.zero_grad()
            (loss / args.accum_steps).backward()



            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad_accumulator[name] += param.grad.detach().abs()

            pred = output.argmax(dim=1)

            if y.ndim == 2:
                target = y.argmax(dim=1)
            else:
                target = y

            acc = (pred == target).float().mean()
            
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

        
        
        
        
        
        #tracker.report_epoch(epoch)
        tracker.report_epoch(epoch)




        if args.test:
            if epoch %10 == 0:
                with open(os.path.join(args.out_dir, 'test_PGD20.txt'),'a') as new:
                    args.eval_iters = 20
                    args.eval_restarts = 1
                    pgd_loss, pgd_acc = evaluate_pgd(args, model, test_loader)
                    logger.info('test_PGD20 : loss {:.4f} acc {:.4f}%'.format(pgd_loss, pgd_acc*100))
                    new.write(f'epoch{epoch}:pgd_loss{pgd_loss},pgd_acc{pgd_acc}\n')
                with open(os.path.join(args.out_dir, 'test_acc.txt'), 'a') as new:
                    meter_test = evaluate_natural(args, model, test_loader, verbose=False)
                    new.write('{}\n'.format(meter_test))

            clean_test_loss, clean_test_acc = evaluate_clean(model, test_loader)
            print(f"Epoch {epoch+1}/{args.epochs} | "
                f"Clean Test Loss: {clean_test_loss:.4f}, Clean Test Acc: {clean_test_acc*100:.2f}%")
            
        opt.zero_grad()        



        if epoch % 5 == 0:
            torch.save({f'state_dict{epoch}': model.state_dict(), 'epoch': epoch, 'opt': opt.state_dict()}, path)
            logger.info('Checkpoint saved to {}'.format(path))
        if epoch == args.epochs:
            torch.save(model.state_dict(), os.path.join(args.out_dir, 'final_checkpoints'))

train_adv(args, model, train_loader, test_loader, logger)






#tracker.report_global()
tracker.report_global()






torch.save(grad_accumulator, os.path.join(args.out_dir, "accumulated_gradients.pth"))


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

at_path = os.path.join(args.out_dir, 'result_'+'_autoattack.txt')
evaluate_aa(args, model,at_path, args.AA_batch)