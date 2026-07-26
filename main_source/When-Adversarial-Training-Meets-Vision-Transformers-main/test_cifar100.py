import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import numpy as np
import torch.nn.functional as F
from parser_test_cifar100 import get_args
from auto_LiRPA.utils import MultiAverageMeter
from utils import *
from pgd import evaluate_pgd, evaluate_CW, evaluate_clean
from model import ViT
from torchvision import datasets, transforms
from autoattack import AutoAttack

args = get_args()

cifar10_mean = (0.4914, 0.4822, 0.4465)
cifar10_std = (0.2471, 0.2435, 0.2616)
cifar100_mean = (0.5071, 0.4867, 0.4408)
cifar100_std = (0.2675, 0.2565, 0.2761)
imagenet_mean = (0.485, 0.456, 0.406)
imagenet_std = (0.229, 0.224, 0.225)

np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)

resize_size = args.resize
crop_size = args.crop

if args.dataset=="cifar":
    num_classes = 10
elif args.dataset == 'cifar100':
    num_classes = 100
elif args.dataset=="imagenette":
    num_classes = 200


train_loader, test_loader= get_loaders(args)

image_size = args.resize
patch_size = args.patch

device = torch.device("cuda")

def normalize(args, X):
    if args.dataset=="cifar":
        mu = torch.tensor(cifar10_mean).view(3, 1, 1).cuda()
        std = torch.tensor(cifar10_std).view(3, 1, 1).cuda()
    elif args.dataset == 'cifar100':
        mu = torch.tensor(cifar100_mean).view(3, 1, 1).cuda()
        std = torch.tensor(cifar100_std).view(3, 1, 1).cuda()        
    elif args.dataset=="imagenette" or args.dataset=="imagenet" :
        mu = torch.tensor(imagenet_mean).view(3, 1, 1).cuda()
        std = torch.tensor(imagenet_std).view(3, 1, 1).cuda()
    return (X - mu) / std

def evaluate_aa(args, model,aa_batch=128):
    if args.dataset=="cifar":
        test_transform_nonorm = transforms.Compose([
            transforms.ToTensor()
        ])
        test_dataset_nonorm = datasets.CIFAR10(
        args.data_dir, train=False, transform=test_transform_nonorm, download=True)
    if args.dataset=="cifar100":
        test_transform_nonorm = transforms.Compose([
            transforms.ToTensor()
        ])
        test_dataset_nonorm = datasets.CIFAR100(
        args.data_dir, train=False, transform=test_transform_nonorm, download=True)
    if args.dataset=="imagenette" or args.dataset=="imagenet" :
        test_transform_nonorm = transforms.Compose([
            transforms.Resize([args.resize, args.resize]),
            transforms.ToTensor()
        ])
        test_dataset_nonorm = datasets.ImageFolder('./dataset/tiny-imagenet-200/val',test_transform_nonorm)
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
    adversary = AutoAttack(new_model, norm='Linf', eps=epsilon, version='standard')
    X_adv = adversary.run_standard_evaluation(x_test, y_test, bs=aa_batch)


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

opt = torch.optim.SGD(model.parameters(), lr=args.lr_max, momentum=args.momentum, weight_decay=args.weight_decay)

ckpt = torch.load('trained_models/different_datasets/natural_cifar100_vit.pth', map_location=device)
ckpt = {k.replace('module.', ''): v for k, v in ckpt.items()}

model.load_state_dict(ckpt, strict=False)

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
        avg_loss = meter.avg('test_loss')
        avg_acc = meter.avg('test_acc')

        if verbose:
            print(f"Test Loss: {avg_loss:.4f}, Test Acc: {avg_acc:.4f}")

        return avg_loss, avg_acc


clean_loss, clean_acc = evaluate_natural(args, model, test_loader, verbose=False)
print('clean : loss {:.4f} acc {:.4f}'.format(clean_loss, clean_acc))

cw_loss, cw_acc = evaluate_CW(args, model, test_loader)
print('cw20 : loss {:.4f} acc {:.4f}'.format(cw_loss, cw_acc))

pgd_loss, pgd_acc = evaluate_pgd(args, model, test_loader)
print('PGD20 : loss {:.4f} acc {:.4f}'.format(pgd_loss, pgd_acc))

args.eval_iters = 100
pgd_loss, pgd_acc = evaluate_pgd(args, model, test_loader)
print('PGD100 : loss {:.4f} acc {:.4f}'.format(pgd_loss, pgd_acc))

evaluate_aa(args, model,aa_batch=128)


