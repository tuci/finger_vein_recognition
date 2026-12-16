import numpy as np
import torch, math, warnings
import argparse, os
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from dataloader import dataloader_miurasearch
from cae_models import CAE_patch

warnings.filterwarnings("ignore")

# parse command line arguments
parser = argparse.ArgumentParser(description='Train with weighted MSE')
parser.add_argument('--database', help='Path for database', nargs='+', type=str)
parser.add_argument('--savepath', help='Folder for saved figures', nargs='+', type=str)
parser.add_argument('--modelfolder', help='Folder for model saves', nargs='+', type=str)

args = parser.parse_args()
database = args.database[0]
saveto = args.savepath[0]
modelfolder = args.modelfolder[0]

if not os.path.exists(saveto):
    os.mkdir(saveto)

if not os.path.exists(modelfolder):
    os.mkdir(modelfolder)

# generate grid image for gray scale images
def grid_image(images):
    # make grid image
    b_size, c, h, w = images.shape  # image size
    nCol = 8  # 16 images per row
    # number of images per column
    nRow = int(math.ceil(b_size / nCol))
    padding = 10
    h_grid = nRow * h + (nRow + 1) * padding
    w_grid = nCol * w + (nCol + 1) * padding
    grid_image = np.zeros((h_grid, w_grid))

    # fill grid image
    steph = padding + h
    stepw = padding + w
    rowTop = padding
    colLeft = padding
    for img in images:
        rowBottom = rowTop + h
        colRight = colLeft + w
        grid_image[rowTop:rowBottom, colLeft:colRight] = img[0, :, :]
        colLeft = colLeft + stepw
        if colLeft >= w_grid:
            colLeft = padding
            rowTop = rowTop + steph
    return grid_image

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

def validate(val_loader, model, criterion, optimiser, device, epoch, savepath):
    # randomly select a batch to generate grid image
    rand_batch = np.random.randint(val_loader.__len__(), size=1)[0]
    # switch to train model
    model.eval()
    running_loss = 0.0
    for idx, image in enumerate(val_loader):
        image = image.to(device)
        optimiser.zero_grad()
        output = model(image)
        # save inout and output images if the batch is selected
        input_grid_val = grid_image(image.detach().cpu().numpy())
        output_grid_val = grid_image(output.detach().cpu().numpy())
        # save figures
        figin, axin = plt.subplots(1, 2)
        axin = axin.ravel()
        axin[0].imshow(input_grid_val, cmap='gray')
        axin[1].imshow(output_grid_val, cmap='gray')
        plt.title('Input images - Epoch {}'.format(epoch))
        plt.savefig(savepath + '/Input/input_grid_epoch{}.png'.format(epoch))
        plt.close(figin)
        # plt.show(block=False)

        figout, axout = plt.subplots(1, 2)
        axout = axout.ravel()
        axout[0].imshow(input_grid_val, cmap='gray')
        axout[1].imshow(output_grid_val, cmap='gray')
        plt.title('Output images - Epoch {}'.format(epoch))
        plt.savefig(savepath + '/Output/output_grid_epoch{}.png'.format(epoch))
        plt.close(figout)

        loss = criterion(image, output)
        # sum all batch losses
        running_loss += loss.detach().item()

    avr_loss = running_loss / val_loader.__len__()
    return avr_loss

def main():

    num_epochs_cae = 90
    batch_size = 64
    lr = 1e-3

    # saveto = './figures/train_enhanced/'

    # # train data for CAE
    # trainset = './database/ut_train/'
    cae_trainset = dataloader_miurasearch(database + '/train/', mode='train')
    cae_trainloader = DataLoader(cae_trainset, batch_size=batch_size, shuffle=True, num_workers=0)

    # val data for CAE
    # validationset = './database/ut_val/'
    cae_valset = dataloader_miurasearch(database + '/validation/', mode='train')
    cae_valloader = DataLoader(cae_valset, batch_size=batch_size, shuffle=False, num_workers=0)

    # select cuda device
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'No GPU found')

    weight_decay = [0, 1e-4, 1e-6, 1e-8, 1e-10]
    for wd in weight_decay:
        savewd = saveto + '/WD{}/'.format(wd)
        modelwd = modelfolder + '/WD{}/'.format(wd)
        if not os.path.exists(savewd):
            os.mkdir(savewd)
            os.mkdir(savewd + '/Input/')
            os.mkdir(savewd + '/Output/')

        if not os.path.exists(modelwd):
            os.mkdir(modelwd)

        # create cae network
        cae_model = CAE_patch(num_layers=6, in_channels=16, disable_decoder=False).to(device)

        # optimiser
        optimiser_cae = optim.Adam(cae_model.parameters(), lr=lr, weight_decay=wd)

        # cae criterion/loss
        criterion_cae = nn.L1Loss()

        # train CAE
        cae_loss = []
        val_loss = []
        for epoch in range(num_epochs_cae):
            if np.mod(epoch, 30) == 0 and epoch != 0:
                for group in optimiser_cae.param_groups:
                    group['lr'] = lr / 10
                print('Reducing Lr from {} to {}'.format(lr, lr / 10))
                lr /= 10

            epoch_loss = train(cae_trainloader, cae_model, criterion_cae, optimiser_cae, device)
            # epoch_gave.append(ave)
            epoch_loss_val = validate(cae_valloader, cae_model, criterion_cae, optimiser_cae, device,
                                  epoch, savewd)
            # for each 10 epochs save figures
            if epoch % 10 == 0 or epoch == num_epochs_cae - 1:
                modelfile = modelwd + '/model_cae_epoch{}.pt'.format(epoch)
                save_model(cae_model, optimiser_cae, epoch, modelfile)

            cae_loss.append(epoch_loss)
            val_loss.append(epoch_loss_val)

            # display the epoch training loss
            print("epoch : {}/{}, train loss = {:.4f} validation loss(w) = {:.4f} ".format(epoch + 1, num_epochs_cae,
                                                                                   epoch_loss, epoch_loss_val))

        # plot rain loss of cae
        axEpoch = np.arange(1, num_epochs_cae + 1)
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
