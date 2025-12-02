#trying focal loss
# this script includes the pos_weights thus the name of the script and model saved ends with pw for pos_weights
# and the normalization method used here is dividing each pixel by the max pixel value
# changed: now normalizing the whole image before making the tiles as opposed to earlier where I was normalizing the tiles
# does not include  scheduler
# also printing the epoch at which the best model is being saved

import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt

import torch
import sys

from pathlib import Path
from torchvision.transforms import transforms
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

 
file_names = Path("/home/akaur101/data/cross_validation/file_names_per_fold")

fold = int(sys.argv[1])
epochs = int(sys.argv[2])

image_dir = Path(sys.argv[3])
mask_dir = Path(sys.argv[4])
        
print("Image Directory: ", image_dir)
print("Mask Director: ", mask_dir)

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
test_image_paths = {}

for fold_num, filenames in train_image_names.items():
    train_image_paths[fold_num] = [image_dir / f for f in filenames]

for fold_num, filenames in test_image_names.items():
    test_image_paths[fold_num] = [image_dir / f for f in filenames]

train_mask_paths = {}
test_mask_paths = {}

for fold_num, filenames in train_image_names.items():
    train_mask_paths[fold_num] = [mask_dir / f for f in filenames]

for fold_num, filenames in test_image_names.items():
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


print("Length of train images: ", len(train_images))
print("Length of train_masks: ", len(train_masks))
print("Length of val images: ", len(val_images))
print("Length of val masks: ", len(val_masks))


class UNetDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
         
    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = plt.imread(self.image_paths[index]).astype(float)
        image_nor = image/np.max(image)
        mask = plt.imread(self.mask_paths[index]).astype(float) 
        mask[mask>0]=1

        h, w = image.shape
        start = (h - 388) // 2
        image_tile = image_nor[start:start+388, start:start+388]
        mask_tile = mask[start:start+388, start:start+388]

        pad_size = (572 - 388) // 2
        image_tile = np.pad(image_tile, pad_size, mode='reflect')
       #image_tile = image_tile / np.max(image_tile)  

        image_tensor = torch.tensor(image_tile, dtype=torch.float32).unsqueeze(0)
        mask_tensor = torch.tensor(mask_tile, dtype=torch.float32).unsqueeze(0)

        if self.transform:
            image_tensor = self.transform(image_tensor)
            mask_tensor = self.transform(mask_tensor)

        return image_tensor, mask_tensor


train_dataset = UNetDataset(
    train_images, train_masks,
    transform = None
)
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

val_dataset = UNetDataset(
    val_images, val_masks,
    transform = None
)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=True)

# Define device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)



#original unet
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=0), 
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=0),  
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    
    def __init__(self, in_channels=1, out_channels=1):
        super(UNet, self).__init__()
        
        self.encoder1 = DoubleConv(in_channels, 64)   
        self.encoder2 = DoubleConv(64, 128)           
        self.encoder3 = DoubleConv(128, 256)         
        self.encoder4 = DoubleConv(256, 512)          
        
        self.bottleneck = DoubleConv(512, 1024)       

        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)  
        self.decoder4 = DoubleConv(1024, 512)                                  

        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)   
        self.decoder3 = DoubleConv(512, 256)                                   

        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)   
        self.decoder2 = DoubleConv(256, 128)                                   

        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)    
        self.decoder1 = DoubleConv(128, 64)                                   

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)          

    def crop(self, encoder_feature, decoder_feature):
        batch_size, channels, decoder_height, decoder_width = decoder_feature.shape
        return encoder_feature[:, :, :decoder_height, :decoder_width]

    def forward(self, x):
        enc1 = self.encoder1(x)   
        x = F.max_pool2d(enc1, 2) 

        enc2 = self.encoder2(x)  
        x = F.max_pool2d(enc2, 2) 

        enc3 = self.encoder3(x)  
        x = F.max_pool2d(enc3, 2) 

        enc4 = self.encoder4(x)   
        x = F.max_pool2d(enc4, 2) 

        x = self.bottleneck(x)    

        x = self.upconv4(x)       
        x = torch.cat([self.crop(enc4, x), x], dim=1)
        x = self.decoder4(x)      

        x = self.upconv3(x)       
        x = torch.cat([self.crop(enc3, x), x], dim=1)
        x = self.decoder3(x)      

        x = self.upconv2(x)       
        x = torch.cat([self.crop(enc2, x), x], dim=1)
        x = self.decoder2(x)      

        x = self.upconv1(x)       
        x = torch.cat([self.crop(enc1, x), x], dim=1)
        x = self.decoder1(x)      

        x = self.final_conv(x)    
        return x


model = UNet(in_channels=1, out_channels=1)
model = model.float()
model = model.to(device)

# Calculate pos_weight (background/foreground ratio)
total_pos = sum((plt.imread(mask_path) > 0).sum() for mask_path in train_masks)
total_neg = sum((plt.imread(mask_path) == 0).sum() for mask_path in train_masks)
pos_weight = torch.tensor([total_neg / total_pos], device=device)

print(f"Pos weight (bg/fg ratio): {pos_weight.item():.4f}")

alpha = 1.0 / (pos_weight.item() + 1)
print(f"Focal Loss alpha: {alpha:.4f}")
gamma = 2.0

bce_criterion = nn.BCEWithLogitsLoss(reduction='none')

def FocalLoss(predictions, targets, alpha=alpha, gamma=gamma):
    bce_loss = bce_criterion(predictions, targets)
    probs = torch.sigmoid(predictions)
    pt = torch.where(targets == 1, probs, 1 - probs)
    focal_weight = (1 - pt) ** gamma
    alpha_weight = torch.where(targets == 1, alpha, 1 - alpha)
    loss = alpha_weight * focal_weight * bce_loss
    return loss.mean()

criterion = alpha = 1.0 / (pos_weight.item() + 1)
print(f"Focal Loss alpha: {alpha:.4f}")
gamma = 2.0

bce_criterion = nn.BCEWithLogitsLoss(reduction='none')

def FocalLoss(predictions, targets, alpha=alpha, gamma=gamma):
    bce_loss = bce_criterion(predictions, targets)
    probs = torch.sigmoid(predictions)
    pt = torch.where(targets == 1, probs, 1 - probs)
    focal_weight = (1 - pt) ** gamma
    alpha_weight = torch.where(targets == 1, alpha, 1 - alpha)
    loss = alpha_weight * focal_weight * bce_loss
    return loss.mean()


optimizer = optim.Adam(model.parameters(), lr=1e-4)

#scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

save_dir = Path("/home/akaur101/data/f25/unet_models/")


best_val_loss = float('inf')
best_epoch = 0


# Training loop
for epoch in range(epochs):
    model.train()
    running_loss = 0.0  

    for images, masks in train_loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()  
        outputs = model(images.float()) 
        loss = FocalLoss(outputs, masks.float(), alpha=alpha, gamma=gamma)  

        loss.backward() 
        optimizer.step()  

        running_loss += loss.item() 

    epoch_loss = running_loss / len(train_loader)
    
    # Validation Step
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images.float())  
            loss = FocalLoss(outputs, masks.float(), alpha=alpha, gamma=gamma)  
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    
    print(f"Epoch {epoch + 1}, Train Loss: {epoch_loss:.4f}, Val Loss: {val_loss:.4f}")

   # scheduler.step(val_loss)

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch + 1
        best_model_path = save_dir/ f'best_model_dsa_unet_{fold}_epochs{epochs}_pw_focal_loss.pth'
        torch.save(model.state_dict(), best_model_path)  
        print(f"New best model saved at epoch {epoch+1} with val loss: {val_loss:.4f}")
    


print(f"Training completed. Best validation loss: {best_val_loss:.4f} at epoch {best_epoch}")
