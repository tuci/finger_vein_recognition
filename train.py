import numpy as np
import torch, math, json
import argparse, os, random
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from utils.dataloader import dataloader
from cae_models import CAE_patch

# parse command line arguments
parser = argparse.ArgumentParser(description='Train a convolutional autoencoder for figner vein patches')
parser.add_argument('--database', help='Path for database', type=str, required=True)
parser.add_argument('--savepath', help='Folder for saved figures', type=str, required=True)
parser.add_argument('--modelfolder', help='Folder for model saves', type=str, required=True)
parser.add_argument('--num_epochs', help='Number of epochs', default=50, type=int)
parser.add_argument('--batch_size', help='Batch size', default=64, type=int)
parser.add_argument('--lr', help='Learning rate', default=1e-4, type=float)
parser.add_argument('--weight_decay', help='Weight decay', default=1e-8, type=float)
parser.add_argument('--seed', help='Random seed', default=42, type=int)

# generate grid image for gray scale images
def grid_image(images):
    # make grid image
    b_size, c, h, w = images.shape  # image size
    nCol = 8  
    # number of images per column
    nRow = int(math.ceil(b_size / nCol))
    padding = 10
    h_grid = nRow * h + (nRow + 1) * padding
    w_grid = nCol * w + (nCol + 1) * padding

    grid = np.zeros((h_grid, w_grid), dtype=images.dtype)

    for idx, image in enumerate(images):
        row, col = divmod(idx, nCol)

        top = padding + row * (h + padding)
        left = padding + col * (w + padding)

        grid[top:top + h, left:left + w] = image[0]
    return grid

def save_model(model, optimiser, epoch, path_to_model):
    state = {'epoch': epoch + 1,
             'state_dict': model.state_dict(),
             'optim_dict': optimiser.state_dict()}
    torch.save(state, path_to_model)

def train(train_loader, model, criterion, optimiser, device):
    # switch to train model
    model.train()
    running_loss = 0.0

    for idx, image in enumerate(train_loader):
        image = image.to(device)
        optimiser.zero_grad()
        output = model(image)
        loss = criterion(image, output)
        # compute grads and update
        loss.backward()
        optimiser.step()
        # sum all batch losses
        running_loss += loss.detach().item()
    avr_loss = running_loss / train_loader.__len__()
    return avr_loss

@torch.no_grad()
def validate(val_loader, model, criterion, device, epoch, savepath):
    # randomly select a batch to generate grid image
    rand_batch = np.random.randint(val_loader.__len__())

    # switch to model evaluation
    model.eval()

    running_loss = 0.0

    for idx, image in enumerate(val_loader):
        image = image.to(device)
        output = model(image)

        loss = criterion(image, output)
        # sum all batch losses
        running_loss += loss.detach().item()

        # save inout and output images if the batch is selected
        if idx == rand_batch:
            input_grid = grid_image(image.detach().cpu().numpy())
            output_grid = grid_image(output.detach().cpu().numpy())

            fig, axes = plt.subplots(1, 2, figsize=(12, 6))

            axes[0].imshow(input_grid, cmap='gray')
            axes[0].set_title('Input')
            axes[0].axis('off')

            axes[1].imshow(output_grid, cmap='gray')
            axes[1].set_title('Reconstruction')
            axes[1].axis('off')

            fig.suptitle(f'Epoch {epoch + 1}')
            fig.tight_layout()
            fig.savefig(os.path.join(savepath, f'reconstruction_epoch{epoch}.png'))
            plt.close(fig)

    avr_loss = running_loss / val_loader.__len__()
    return avr_loss

def main():
    args = parser.parse_args()

    # set random seed for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # train data for CAE
    cae_trainset = dataloader(f'{args.database}/train/', mode='train')
    cae_trainloader = DataLoader(cae_trainset, batch_size=args.batch_size, shuffle=True, num_workers=0)

    # val data for CAE
    cae_valset = dataloader(f'{args.database}/validation/', mode='train')
    cae_valloader = DataLoader(cae_valset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # select cuda device
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # create folders for saved files and figures
    savewd = f'{args.savepath}/WD{args.weight_decay}/'
    modelwd = f'{args.modelfolder}/WD{args.weight_decay}/'
    os.makedirs(savewd, exist_ok=True)
    os.makedirs(modelwd, exist_ok=True)

    # save training configuration
    config = vars(args).copy()
    config.update({'loss': 'L1Loss', 'optimiser': 'Adam', 'device': str(device),
                   'num_layers': 6, 'in_channels': 16})
    with open(os.path.join(modelwd, 'training_config.json'), 'w') as f:
        json.dump(config, f, indent=4)
    
    # create cae network
    cae_model = CAE_patch(num_layers=6, in_channels=16, disable_decoder=False).to(device)

    # optimiser
    optimiser = optim.Adam(cae_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # cae criterion/loss
    criterion = nn.L1Loss()

    # train CAE
    cae_loss = []
    val_loss = []
    for epoch in range(args.num_epochs):
        epoch_loss = train(cae_trainloader, cae_model, criterion, optimiser, device)
        # epoch_gave.append(ave)
        epoch_loss_val = validate(cae_valloader, cae_model, criterion, device, epoch, savewd)
        # for each 10 epochs save figures
        if epoch % 10 == 0 or epoch == args.num_epochs - 1:
            modelfile = modelwd + '/model_cae_epoch{}.pt'.format(epoch)
            save_model(cae_model, optimiser, epoch, modelfile)

        cae_loss.append(epoch_loss)
        val_loss.append(epoch_loss_val)

        # display the epoch training loss
        print("epoch : {}/{}, train loss = {:.4f} validation loss(w) = {:.4f} ".format(epoch + 1, args.num_epochs,
                                                                                epoch_loss, epoch_loss_val))

    # plot rain loss of cae
    axEpoch = np.arange(1, args.num_epochs + 1)
    figaeloss, axaeloss = plt.subplots()
    axaeloss.plot(axEpoch, cae_loss, label='Train loss', color='b')
    axaeloss.plot(axEpoch, val_loss, label='Validation loss', color='r')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.legend(loc='best')
    plt.title('CAE Train/Val. Loss')
    plt.savefig(savewd + '/train_val_loss.png')
    plt.close()
    # plt.show()

if __name__ == '__main__':
    main()
