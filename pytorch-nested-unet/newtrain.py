import argparse
import os
from collections import OrderedDict
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.optim import lr_scheduler
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import numpy as np

# --- All imports are corrected here ---
import archs
from newdataset import MultiTaskAneurysmDataset
from metrics import dice_coef, accuracy
from utils import AverageMeter

ARCH_NAMES = archs.__all__

def parse_args():
    parser = argparse.ArgumentParser()

    # --- IMPORTANT: Update this base path to match your folder ---
    base_path = "C:/Users/divya/Desktop/brainAneurism/pytorch-nested-unet/data/"
    
    parser.add_argument('--data_root', default=os.path.join(base_path, 'subset_data/'),
                        help='Folder containing the "series" and "segmentations" folders')
    parser.add_argument('--train_csv', default=os.path.join(base_path, 'train.csv'),
                        help='Full path to the training CSV file')
    parser.add_argument('--localize_csv', default=os.path.join(base_path, 'train_localizers.csv'),
                        help='Full path to the localization CSV file')
    
    parser.add_argument('--name', default=None, help='model name for saving')
    parser.add_argument('--epochs', default= 20 , type=int)
    parser.add_argument('-b', '--batch_size', default=8, type=int)
    parser.add_argument('--arch', '-a', metavar='ARCH', default='NestedUnetWithClassifier', choices=ARCH_NAMES)
    parser.add_argument('--input_channels', default=1, type=int)
    parser.add_argument('--num_classes_cls', default=14, type=int)
    parser.add_argument('--optimizer', default='Adam', choices=['Adam', 'SGD'])
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--scheduler', default='CosineAnnealingLR', choices=['CosineAnnealingLR', 'ReduceLROnPlateau'])
    parser.add_argument('--min_lr', default=1e-6, type=float)
    parser.add_argument('--patience', default=5, type=int)
    # Use 0 for num_workers on Windows to avoid errors
    parser.add_argument('--num_workers', default=0, type=int) 

    config = parser.parse_args()
    return config

def train(train_loader, model, seg_criterion, cls_criterion, optimizer, device):
    avg_meters = {'loss': AverageMeter(), 'dice': AverageMeter(), 'cls_acc': AverageMeter()}

    model.train()
    pbar = tqdm(total=len(train_loader))
    
    for image, mask_target, class_target in train_loader:
        # --- MODIFIED: Sends data to the correct device (CPU or GPU) ---
        image = image.to(device)
        mask_target = mask_target.to(device)
        class_target = class_target.to(device)

        mask_pred, class_pred = model(image)

        seg_loss = seg_criterion(mask_pred, mask_target)
        cls_loss = cls_criterion(class_pred, class_target)
        
        total_loss = seg_loss + 0.5 * cls_loss
        
        # --- CORRECTED: Using dice_coef as requested ---
        dice = dice_coef(mask_pred, mask_target)
        acc = accuracy(class_pred, class_target)

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        avg_meters['loss'].update(total_loss.item(), image.size(0))
        avg_meters['dice'].update(dice, image.size(0))
        avg_meters['cls_acc'].update(acc, image.size(0))

        postfix = OrderedDict([('loss', avg_meters['loss'].avg), ('dice', avg_meters['dice'].avg), ('cls_acc', avg_meters['cls_acc'].avg)])
        pbar.set_postfix(postfix)
        pbar.update(1)
    pbar.close()

    return OrderedDict([('loss', avg_meters['loss'].avg), ('dice', avg_meters['dice'].avg), ('cls_acc', avg_meters['cls_acc'].avg)])

def validate(val_loader, model, seg_criterion, cls_criterion, device):
    avg_meters = {'loss': AverageMeter(), 'dice': AverageMeter(), 'cls_acc': AverageMeter()}

    model.eval()
    with torch.no_grad():
        pbar = tqdm(total=len(val_loader))
        for image, mask_target, class_target in val_loader:
            # --- MODIFIED: Sends data to the correct device ---
            image = image.to(device)
            mask_target = mask_target.to(device)
            class_target = class_target.to(device)

            mask_pred, class_pred = model(image)
            
            seg_loss = seg_criterion(mask_pred, mask_target)
            cls_loss = cls_criterion(class_pred, class_target)
            total_loss = seg_loss + 0.5 * cls_loss

            # --- CORRECTED: Using dice_coef as requested ---
            dice = dice_coef(mask_pred, mask_target)
            acc = accuracy(class_pred, class_target)

            avg_meters['loss'].update(total_loss.item(), image.size(0))
            avg_meters['dice'].update(dice, image.size(0))
            avg_meters['cls_acc'].update(acc, image.size(0))

            postfix = OrderedDict([('loss', avg_meters['loss'].avg), ('dice', avg_meters['dice'].avg), ('cls_acc', avg_meters['cls_acc'].avg)])
            pbar.set_postfix(postfix)
            pbar.update(1)
        pbar.close()

    return OrderedDict([('loss', avg_meters['loss'].avg), ('dice', avg_meters['dice'].avg), ('cls_acc', avg_meters['cls_acc'].avg)])

def main():
    config = vars(parse_args())

    if config['name'] is None:
        config['name'] = '%s_multitask' % config['arch']
    os.makedirs('models/%s' % config['name'], exist_ok=True)

    print('-' * 20)
    for key in config:
        print('%s: %s' % (key, config[key]))
    print('-' * 20)

    with open('models/%s/config.yml' % config['name'], 'w') as f:
        yaml.dump(config, f)

    # --- THIS IS THE "DEVICE" SWITCH THAT FIXES THE CUDA ERROR ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # --- MODIFIED: Loss functions are sent to the correct device ---
    seg_criterion = nn.BCEWithLogitsLoss().to(device)
    cls_criterion = nn.CrossEntropyLoss().to(device)
    
    # --- MODIFIED: Model is created and sent to the correct device ---
    model = archs.__dict__[config['arch']](
        num_classes_cls=config['num_classes_cls'],
        input_channels=config['input_channels']
    ).to(device)

    params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(params, lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'], eta_min=config['min_lr'])

    # --- Data loading is now corrected and robust ---
    full_dataset = MultiTaskAneurysmDataset(
        train_csv_path=config['train_csv'],
        localize_csv_path=config['localize_csv'],
        data_root=config['data_root']
    )
    
    dataset_size = len(full_dataset)
    indices = list(range(dataset_size))
    split = int(np.floor(0.2 * dataset_size))
    np.random.seed(42)
    np.random.shuffle(indices)
    train_indices, val_indices = indices[split:], indices[:split]

    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config['batch_size'], shuffle=True,
        num_workers=config['num_workers'], drop_last=True)
        
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=config['batch_size'], shuffle=False,
        num_workers=config['num_workers'], drop_last=False)

    log = OrderedDict([
        ('epoch', []), ('lr', []), ('loss', []), ('dice', []), ('cls_acc', []),
        ('val_loss', []), ('val_dice', []), ('val_cls_acc', [])
    ])

    best_dice = 0
    for epoch in range(config['epochs']):
        print('Epoch [%d/%d]' % (epoch, config['epochs']))

        train_log = train(train_loader, model, seg_criterion, cls_criterion, optimizer, device)
        val_log = validate(val_loader, model, seg_criterion, cls_criterion, device)

        scheduler.step()

        print('loss %.4f - dice %.4f - cls_acc %.4f - val_loss %.4f - val_dice %.4f - val_cls_acc %.4f'
              % (train_log['loss'], train_log['dice'], train_log['cls_acc'],
                 val_log['loss'], val_log['dice'], val_log['cls_acc']))

        log['epoch'].append(epoch)
        log['lr'].append(optimizer.param_groups[0]['lr'])
        log['loss'].append(train_log['loss'])
        log['dice'].append(train_log['dice'])
        log['cls_acc'].append(train_log['cls_acc'])
        log['val_loss'].append(val_log['loss'])
        log['val_dice'].append(val_log['dice'])
        log['val_cls_acc'].append(val_log['cls_acc'])

        pd.DataFrame(log).to_csv('models/%s/log.csv' % config['name'], index=False)

        # Save the latest epoch weights to model.pth, so the file reflects the final epoch.
        torch.save(model.state_dict(), 'models/%s/model.pth' % config['name'])

        # Also keep the best validation dice checkpoint in a separate file.
        if val_log['dice'] > best_dice:
            torch.save(model.state_dict(), 'models/%s/model_best.pth' % config['name'])
            best_dice = val_log['dice']
            print("=> saved best model")

if __name__ == '__main__':
    main()

