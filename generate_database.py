import argparse, os 
from preprocessing.process_image_set import *
from utils.lmdb_database import make_lmdb
from utils.extract_patches_image_set import extract_patches_image_set
from utils.read_images import  Device 

# parse command line arguments
parser = argparse.ArgumentParser(description='Generate databases')
parser.add_argument('--datapath', help='image path', type=str, required=True)
parser.add_argument('--dbpath', help='database path', type=str, required=True)
parser.add_argument('--numsubject', help='Number of subjects(def. 74)', default=74, type=int)
parser.add_argument('--patch_size', help='Patch size', default=64, type=int)
parser.add_argument('--slide', help='Stride', default=20, type=int)
parser.add_argument('--device', help='Database', type=str, required=True)


def generate_lmdb_patch(subjects, dbpath, psize=64, slide=25):
    # compute image properties
    props = compute_properties_image_set(subjects, histEq=True, correctStripes=False)

    trainlen = (len(props) * 2) // 3
    trainpartition = props[0:trainlen]

    # extact patch pairs
    trainpartition = extract_patches_image_set(trainpartition, patchSize=(psize, psize),
                                        slide=(slide, slide))

    # prepare patchset
    patchset = patch_set(trainpartition)

    print('Num patches {}'.format(len(patchset)))
    # save patches in database
    # flip patches
    patches = flip_patches(patchset)
    print('# patches - train(after flip): {}'.format(len(patches)))

    make_lmdb(patches, dbpath + '/train/', mapsize=int(1e8))

    # validation part
    valpartition = props[trainlen:]
    valpartition = extract_patches_image_set(valpartition, patchSize=(psize, psize),
                                        slide=(slide, slide))
    # prepare patchset
    patchset = patch_set(valpartition)
    print('# patches - val.: {}'.format(len(patchset)))
    # generate database
    make_lmdb(patchset, dbpath=dbpath + '/validation/', mapsize=int(1e8))

def patch_set(imageset):
    patchset = []
    for finger in imageset:
        for image in finger:
            patchset.extend(image.patches.patches)
    return patchset

def flip_patches(patchset):
    copyarray = np.copy(patchset)
    for patch in patchset:
        flipgray = np.expand_dims(cv2.flip(patch, 0), axis=0)
        copyarray = np.append(copyarray, flipgray, axis=0)
    return copyarray

if __name__ == '__main__':
    args = parser.parse_args()

    # read images
    data = Device(device=args.device)
    images = data.read_device(args.datapath, nSub=args.numsubject, mode='cae')
    
    os.makedirs(args.dbpath, exist_ok=True)
    generate_lmdb_patch(images, dbpath=args.dbpath, psize=args.patch_size, slide=args.slide)
