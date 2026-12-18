import numpy as np
import matplotlib.pyplot as plt
import torch, os, argparse, json
import torch.nn.functional as F
from cae_models import CAE_patch
from utils.dataloader import dataloader
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.optimize import brentq
from scipy.interpolate import interp1d

# parse command line arguments
parser = argparse.ArgumentParser(description='Dual-branch model evaluation')
parser.add_argument('--database', help='Lmdb Database folder', type=str, required=True)
parser.add_argument('--modelfile', help='Weight file', type=str, required=True)
parser.add_argument('--savefolder', help='Folder for saved figures', type=str, required=True)
parser.add_argument('--ch', help='Vertical displacement(Def. 10)', default=10, type=int)
parser.add_argument('--cw', help='Horizontal displacement(Def. 30)', default=30, type=int)
parser.add_argument('--patchsize', help='Patch size (def 64)', default=64, type=int)
parser.add_argument('--slide', help='Slide(Def. 15)', default=15, type=int)
parser.add_argument('--fx', help='Vertical scale(Def. 1.0)', default=1.0, type=float)
parser.add_argument('--fy', help='Horizontal scale(Def. 1.0)', default=1.0, type=float)

def load_model(model, path, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    return model.to(device)

@ torch.no_grad()
def patch_latents(patchmatrix, model, device): 
    _, m, n, _ , _= patchmatrix.shape
    # define empty latent matrix
    latent_matrix = torch.zeros((m, n, 1, 32))
    for row in range(m):
        for col in range(n):
            patch = patchmatrix[0, row, col]

            if torch.isnan(patch).all():
                latent_matrix[row, col, 0] = torch.nan
                continue

            gray = patch.unsqueeze(0).unsqueeze(0).float()
            latent_matrix[row, col, 0] = model(gray.to(device)).cpu()
    return latent_matrix

def miura_search(reflatent, probelatent, step_size=1): 
    m, n, _, _ = reflatent.shape
    k, l, _, _ = probelatent.shape

    if (m-k) < 0:
        probelatent = probelatent[:m, :, :, :]
        k = m

    n_candidates = (int((m-k) / step_size) + 1) * (int((n-l) / step_size) + 1)
    num_candidate = 0
    image_pair_sim = np.zeros((n_candidates, 3))
    probe_latent = probelatent.view(1, k * l, 1, 32)[0]
    for i in range(0, m-k+1, step_size):
        for j in range(0, n-l+1, step_size):
            ref_candidate = reflatent[i:i+k, j:j+l, :, :]
            ref_candidate = ref_candidate.contiguous().view(1, ref_candidate.shape[0]*ref_candidate.shape[1], 1, 32)[0]
            candidate_sim = []
            for ref, probe in zip(ref_candidate, probe_latent):
                # skip comparison if the reference patch does not exists
                if torch.isnan(ref[0]).all():
                    continue
                sim = F.cosine_similarity(ref, probe).detach().item()
                candidate_sim.append(sim)
            if len(candidate_sim) == 0:
                break
            image_pair_sim[num_candidate][0] = np.mean(candidate_sim)
            image_pair_sim[num_candidate][1] = i
            image_pair_sim[num_candidate][2] = j
            num_candidate += 1
    image_pair_sim = np.transpose(image_pair_sim)
    return np.max(image_pair_sim[0, :])

def evaluate(genuine, imposter):
    labels = [1] * len(genuine) + [0] * len(imposter)
    scores = np.append(genuine, imposter)

    # evaluation
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    auc = roc_auc_score(labels, scores)
    eer = brentq(lambda x: 1. - x - interp1d(fpr, tpr)(x), 0., 1.)

    return [fpr, tpr], auc, eer

def compute_similarity_histograms(genuine, imposter):
    scores = np.append(genuine, imposter)
    labels = [1] * len(genuine) + [0] * len(imposter)
    stepSize = .02
    axisRange = np.append(np.arange(0.0, 1.0, stepSize), 1.0)
    nRange = axisRange.size
    axisNGenuine = np.zeros(nRange)
    axisNImposter = np.zeros(nRange)
    for score, label in zip(scores, labels):
        rangeIndex = 0
        while (score > axisRange[rangeIndex]) and (rangeIndex < nRange):
            rangeIndex += 1
        if label == 1:
            axisNGenuine[rangeIndex] += 1.
        else:
            axisNImposter[rangeIndex] += 1.
    nGenuine = np.count_nonzero(labels)
    nImposter = len(labels) - nGenuine
    axisNImposter /= nImposter / 100
    axisNGenuine /= nGenuine / 100

    return axisNGenuine, axisNImposter

if __name__ == '__main__':
    args = parser.parse_args()

    # define model
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # folder for saved files and figures
    os.makedirs(args.savefolder, exist_ok=True)

    # save evaluation configuration
    config = vars(args).copy()
    config['device'] = str(device)
    with open(os.path.join(args.savefolder, 'evaluation_config.json'), 'w') as f:
        json.dump(config, f, indent=4)

    model = CAE_patch(num_layers=6, in_channels=16, disable_decoder=True).to(device)
    model = load_model(model, args.modelfile, device)
    model.eval()

    # data loaders
    matedloader = dataloader(f'{args.database}/mated/', patchSize=(args.patchsize, args.patchsize), 
                             scale=(args.fx, args.fy), slide=args.slide, maxshift=(args.ch, args.cw), 
                             correctEdges=True, mode='eval')
    matedloader = DataLoader(matedloader, batch_size=1, shuffle=False, num_workers=0)
    nonmatedloader = dataloader(f'{args.database}/nonmated/', patchSize=(args.patchsize, args.patchsize), 
                                scale=(args.fx, args.fy), slide=args.slide, maxshift=(args.ch, args.cw), 
                                correctEdges=True, mode='eval')
    nonmatedloader = DataLoader(nonmatedloader, batch_size=1, shuffle=False, num_workers=0)

    matedscores = []
    nonmatedscores = []
    # loop over dataloader objects
    for i, (refpatches, probepatches) in enumerate(matedloader):
        # get mated pair latent vectors and score
        matedreference = patch_latents(refpatches[0], model, device)
        matedprobe = patch_latents(probepatches[0], model, device)
        matedscore = miura_search(matedreference, matedprobe)
        matedscores.append(matedscore)

    for i, (refpatches, probepatches) in enumerate(nonmatedloader):
        # get non-mated pair latent vectors and score
        nonmatedreference = patch_latents(refpatches[0], model, device)
        nonmatedprobe = patch_latents(probepatches[0], model, device)
        nonmatedscore = miura_search(nonmatedreference, nonmatedprobe)
        nonmatedscores.append(nonmatedscore)

    # # evaluate
    [fpr, tpr], auc, eer = evaluate(matedscores, nonmatedscores)
    matedhist, nonmatedhist = compute_similarity_histograms(matedscores, nonmatedscores)
    np.savetxt(f'{args.savefolder}/matedscores.csv', matedscores, delimiter=',')
    np.savetxt(f'{args.savefolder}/nonmatedscores.csv', nonmatedscores, delimiter=',')
    np.savetxt(f'{args.savefolder}/matedhist.csv', matedhist, delimiter=',')
    np.savetxt(f'{args.savefolder}/nonmatedhist.csv', nonmatedhist, delimiter=',')
    np.savetxt(f'{args.savefolder}/fpr.csv', fpr, delimiter=',')
    np.savetxt(f'{args.savefolder}/tpr.csv', tpr, delimiter=',')
    np.savetxt(f'{args.savefolder}/eer_auc.csv', [eer, auc], delimiter=',')

    print(f'EER: {eer:.4f} - AUC: {auc:.4f}')

    # print histograms
    xRange = np.append(np.arange(0, 1.0, .02), 1.0)
    fig, ax = plt.subplots()
    ax.plot(xRange, matedhist, label='Mated', c='indigo', linewidth=2.5)
    ax.plot(xRange, nonmatedhist, label='Non-mated', c='darkorange', linewidth=2.7,
            linestyle='--')
    ax.set_xlabel('Cosine Similarity')
    ax.set_ylabel('Count(%)')
    ax.legend(loc='best')
    fig.savefig(f'{args.savefolder}/histogram.png')
    fig.set_rasterized(True)
    # plt.show()
    fig.savefig(f'{args.savefolder}/histogram.eps', format='eps', dpi=300)
    plt.close()
