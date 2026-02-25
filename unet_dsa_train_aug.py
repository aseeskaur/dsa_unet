import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pdb
import os

import torch
import torchvision
import random


from pathlib import Path
from scipy.ndimage import zoom
from torchvision.transforms import transforms
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torch.utils.data import TensorDataset
from sklearn.model_selection import train_test_split
import sys


#name of the files used per fold for cross validation
#file_names = Path("/Users/aseeskaur/Documents/rgcnet/cross_validation/file_names_per_fold")
# image_dir = Path("/Users/aseeskaur/Documents/rgcnet/DSA/raw")  
# mask_dir = Path("/Users/aseeskaur/Documents/rgcnet/DSA/gt") 


file_names = Path("/home/akaur101/data/cross_validation/file_names_per_fold")

fold = int(sys.argv[1])
epochs = int(sys.argv[2])

image_dir = Path(sys.argv[3])
mask_dir = Path(sys.argv[4])

train_image_names = {}
test_image_names = {}

# Iterate over each text file in the folder
for file in file_names.glob('*.txt'):
    
    fold_num = int(file.name.split('_')[-1].split('.')[0])
    #print(fold_num)
    
    # Open the file
    with open(file, 'r') as f:
        # Read the lines of the file
        lines = f.readlines()
        
        filenames = [filename.strip() + 'png' for filename in lines[0].split('png') if filename.strip()]

        formatted_filenames = [f"{filename}" for filename in filenames]

        # Check if it's a train or test file based on its name
        if 'train' in file.name:
            train_image_names[fold_num] = formatted_filenames
        elif 'test' in file.name:
            test_image_names[fold_num] = formatted_filenames


train_image_paths = {}
train_mask_paths = {}

test_image_paths = {}
test_mask_paths = {}

for fold_num, filenames in train_image_names.items():
    train_image_paths[fold_num] = [image_dir / f for f in filenames]
    train_mask_paths[fold_num] = [mask_dir / f for f in filenames]

for fold_num, filenames in test_image_names.items():
    test_image_paths[fold_num] = [image_dir / f for f in filenames]
    test_mask_paths[fold_num] = [mask_dir / f for f in filenames]

train_images = train_image_paths[fold]
train_masks = train_mask_paths[fold]
test_images = test_image_paths[fold]
test_masks = test_mask_paths[fold]

train_images, val_images, train_masks, val_masks = train_test_split(
    train_images, 
    train_masks, 
    test_size=0.2, #for validation split
    random_state=42
)

def augment(image, mask):
    augmented_images = [image.copy()]
    augmented_masks = [mask.copy()]

    if random.random() > 0.5:
        k = random.randint(0, 3)
        augmented_images.append(np.rot90(image, k).copy())
        augmented_masks.append(np.rot90(mask, k).copy())

    if random.random() > 0.5:
        augmented_images.append(np.fliplr(image).copy())
        augmented_masks.append(np.fliplr(mask).copy())

    if random.random() > 0.5:
        augmented_images.append(np.flipud(image).copy())
        augmented_masks.append(np.flipud(mask).copy())

    if random.random() > 0.5:
        scale = random.uniform(0.8, 1.2)
        scaled_image = zoom(image, scale, order=1)
        scaled_mask = zoom(mask, scale, order=0)

        h, w = scaled_image.shape
        orig_h, orig_w = image.shape

        start_h = (h - orig_h) // 2
        start_w = (w - orig_w) // 2
        scaled_image = scaled_image[start_h:start_h+orig_h, start_w:start_w+orig_w]
        scaled_mask = scaled_mask[start_h:start_h+orig_h, start_w:start_w+orig_w]

        augmented_images.append(scaled_image.copy())
        augmented_masks.append(scaled_mask.copy())

    return augmented_images, augmented_masks

class DSAPaperDataset(Dataset):
    def __init__(self, image_paths, mask_paths, use_augment=True, patch_size=None, patches_per_image=None):
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.images = []
        self.masks = []

        for img_path, mask_path in zip(image_paths, mask_paths):
            image = plt.imread(img_path).astype(float)
            mask = plt.imread(mask_path).astype(float)
            image = image / np.max(image)
            mask[mask > 0] = 1

            if use_augment:
                aug_images, aug_masks = augment(image, mask)
                self.images.extend(aug_images)
                self.masks.extend(aug_masks)
            else:
                self.images.append(image)
                self.masks.append(mask)

    def __len__(self):
        if self.patch_size and self.patches_per_image:
            return len(self.images) * self.patches_per_image
        return len(self.images)

    def __getitem__(self, index):
        image_index = index // self.patches_per_image if self.patch_size else index

        image = self.images[image_index]
        mask = self.masks[image_index]

        if self.patch_size:
            h, w = image.shape
            ps = self.patch_size

            if h < ps or w < ps:
                pad_h = max(0, ps - h)
                pad_w = max(0, ps - w)
                image = np.pad(image, ((0, pad_h), (0, pad_w)), mode='reflect')
                mask  = np.pad(mask,  ((0, pad_h), (0, pad_w)), mode='reflect')
                h, w  = image.shape

            top = random.randint(0, max(0,h - ps))
            left = random.randint(0, max(0,w - ps))
            image = image[top:top+ps, left:left+ps]
            mask = mask[top:top+ps, left:left+ps]

        image_tensor = torch.tensor(image.copy(), dtype=torch.float32).unsqueeze(0)
        mask_tensor = torch.tensor(mask.copy(), dtype=torch.float32).unsqueeze(0)

        return image_tensor, mask_tensor


# Create training dataset WITHout augmentation
train_dataset = DSAPaperDataset(
    image_paths=train_images,
    mask_paths=train_masks,
    use_augment=True,          
    patch_size=128,
    patches_per_image=200
)

# Create validation dataset WITHOUT augmentation
val_dataset = DSAPaperDataset(
    image_paths=val_images,
    mask_paths=val_masks,
    use_augment=False,         
    patch_size=128,
    patches_per_image=200
)

# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

print(f"Training patches: {len(train_dataset)}")
print(f"Validation patches: {len(val_dataset)}")

# Testing loading one sample
image, mask = train_dataset[0]
print(f"Image shape: {image.shape}")      
print(f"Mask shape: {mask.shape}")       
print(f"Image range: [{image.min():.3f}, {image.max():.3f}]")
print(f"Mask values: {mask.unique()}")    
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.2):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout)
        )
    
    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, dropout=0.2):
        super(UNet, self).__init__()
        
        # Encoder (contracting path) - goes DOWN
        self.enc1 = DoubleConv(in_channels, 64, dropout)    # 128×128 → 128×128, 64 channels
        self.enc2 = DoubleConv(64, 128, dropout)             # 64×64 → 64×64, 128 channels
        self.enc3 = DoubleConv(128, 256, dropout)            # 32×32 → 32×32, 256 channels
        self.enc4 = DoubleConv(256, 512, dropout)            # 16×16 → 16×16, 512 channels
        
        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024, dropout)     # 8×8 → 8×8, 1024 channels
        
        # Decoder (expanding path) - goes UP
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(1024, 512, dropout)           # 1024 because we concatenate
        
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(512, 256, dropout)
        
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256, 128, dropout)
        
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64, dropout)
        
        # Final output layer
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)
    
    def forward(self, x):
        # Encoder - going DOWN
        enc1 = self.enc1(x)                    # 128×128, 64 channels
        x = F.max_pool2d(enc1, 2)              # 64×64
        
        enc2 = self.enc2(x)                    # 64×64, 128 channels
        x = F.max_pool2d(enc2, 2)              # 32×32
        
        enc3 = self.enc3(x)                    # 32×32, 256 channels
        x = F.max_pool2d(enc3, 2)              # 16×16
        
        enc4 = self.enc4(x)                    # 16×16, 512 channels
        x = F.max_pool2d(enc4, 2)              # 8×8
        
        # Bottleneck
        x = self.bottleneck(x)                 # 8×8, 1024 channels
        
        # Decoder - going UP with skip connections
        x = self.upconv4(x)                    # 8×8 → 16×16
        x = torch.cat([enc4, x], dim=1)        # Concatenate enc4 (skip connection)
        x = self.dec4(x)                       # 16×16, 512 channels
        
        x = self.upconv3(x)                    # 16×16 → 32×32
        x = torch.cat([enc3, x], dim=1)        # Concatenate enc3
        x = self.dec3(x)                       # 32×32, 256 channels
        
        x = self.upconv2(x)                    # 32×32 → 64×64
        x = torch.cat([enc2, x], dim=1)        # Concatenate enc2
        x = self.dec2(x)                       # 64×64, 128 channels
        
        x = self.upconv1(x)                    # 64×64 → 128×128
        x = torch.cat([enc1, x], dim=1)        # Concatenate enc1
        x = self.dec1(x)                       # 128×128, 64 channels
        
        # Final output
        x = self.final_conv(x)                 # 128×128, 1 channel
        
        return x
    

# Create the model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = UNet(in_channels=1, out_channels=1, dropout=0.2)
model = model.to(device)

# # Test with a dummy batch
# dummy_input = torch.randn(4, 1, 128, 128).to(device)  # Batch of 4
# dummy_output = model(dummy_input)

# print(f"\nModel Test:")
# print(f"Input shape:  {dummy_input.shape}")
# print(f"Output shape: {dummy_output.shape}")

# Calculate pos_weight for class imbalance
#print("\nCalculating class weights...")
#total_pos = 0
#total_neg = 0

#for mask_path in train_masks:
 #   mask = plt.imread(mask_path)
  #  total_pos += (mask > 0).sum()
   # total_neg += (mask == 0).sum()

#pos_weight = torch.tensor([total_neg / total_pos], device=device)
#print(f"Pos weight (background/foreground ratio): {pos_weight.item():.4f}")

# Loss function
#criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
criterion = nn.BCEWithLogitsLoss()
# Changing optimizer as the paper used SGD
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

save_dir = Path("/home/akaur101/data/sp26/unet/unet_models/")
save_dir.mkdir(parents=True, exist_ok=True)

# Training variables
best_epoch = 0
patience_level = 25
epochs_no_improve = 0
best_val_loss = float('inf')
train_losses = []
val_losses = []

print(f"\nStarting training for {epochs} epochs...")

for epoch in range(1000):
    model.train()  
    running_loss = 0.0
    
    for batch_idx, (images, masks) in enumerate(train_loader):
        
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        
        if (batch_idx + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Batch [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}")
    
    # Average training loss for this epoch
    epoch_loss = running_loss / len(train_loader)
    train_losses.append(epoch_loss)
    
    
    model.eval()  # Set model to evaluation mode
    val_loss = 0.0
    
    with torch.no_grad():  # Don't calculate gradients
        for images, masks in val_loader:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    val_losses.append(val_loss)
    
    # Print epoch summary
    print(f"\n{'='*60}")
    print(f"Epoch [{epoch+1}/{epochs}]")
    print(f"Train Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f}")
    print(f"{'='*60}\n")
    
    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        best_epoch = epoch + 1
        best_model_path = save_dir/ f'best_model_dsa_unet_{fold}_dsa_paper_aug.pth'
        torch.save(model.state_dict(), best_model_path)
        print(f"New best model saved at epoch {epoch+1} with val loss: {val_loss:.4f}")
        print(f"Saved to: {best_model_path}")
        print(f"File exists: {best_model_path.exists()}")

    else:
        epochs_no_improve += 1
        print(f"No improvement for {epochs_no_improve} epochs\n")

    if epoch + 1 > epochs and epochs_no_improve >= patience_level:
        print(f"Early stopping at epoch {epoch + 1}")
        break


print(f"Training completed. Best validation loss: {best_val_loss:.4f} at epoch {best_epoch}")
print(f"Total epochs trained: {len(train_losses)}")

# Plot losses
plt.figure(figsize=(10, 6))
plt.plot(train_losses, label='Training Loss', marker='o')
plt.plot(val_losses, label='Validation Loss', marker='o')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title(f'Training Progress - Fold {fold}')
plt.legend()
plt.grid(True)
plt.savefig(f'training_curve_fold{fold}_dsa_paper_aug.png')
plt.show()
print(f"Training curve saved as training_curve_fold{fold}.png")
