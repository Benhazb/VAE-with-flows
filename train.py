"""Training procedure for NICE.
"""

import argparse
import torch, torchvision
from torchvision import transforms
import numpy as np
from VAE import Model
import matplotlib.pyplot as plt
import json
from sklearn.manifold import TSNE

import random, numpy as np, torch
random.seed(0); np.random.seed(0); torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def train(vae, trainloader, optimizer, epoch):
    # single epoch training
    vae.train()  # set to training mode
    #TODO
    total_loss = 0
    for batch_idx, (data,_) in enumerate(trainloader):
        data = data.to(vae.device)
        optimizer.zero_grad()

        recon, mu, logvar, log_det, z0, zK = vae(data)

        bce, kl = vae.loss(data, recon, mu, logvar, zK, log_det, z0, return_parts=True)

        warmup_epochs = 20
        kl_weight = min(1.0, (epoch + 1) / warmup_epochs)

        loss = bce + kl_weight * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 5.0)
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(trainloader.dataset)
    print(f'Epoch {epoch}: Train Loss = {avg_loss:.4f}')
    return avg_loss

def test(vae, testloader, filename, epoch):
    #  Evaluate on test set. 
    # save samples and a reconstruction grid for the first batch.
    vae.eval()  # set to inference mode
    with torch.no_grad():
        samples = vae.sample(args.sample_size)
        torchvision.utils.save_image(torchvision.utils.make_grid(samples),
                                     './samples/' + filename + 'epoch%d.png' % epoch)
        total_loss = 0
        #TODO
        for batch_idx, (data,_) in enumerate(testloader):
            data = data.to(vae.device)
            recon, mu, logvar, log_det, z0, zK = vae(data)
            loss = vae.loss(data, recon, mu, logvar, zK, log_det, z0)
            if batch_idx == 0:
                grid = torch.cat([data[:16], recon[:16]], dim=0)
                torchvision.utils.save_image(torchvision.utils.make_grid(grid, nrows=16),
                f'./samples/{filename}epoch{epoch}_recon_vs_input.png')

            total_loss += loss.item()
    avg_loss = total_loss / len(testloader.dataset)
    print(f"Epoch {epoch}: Test Loss = {avg_loss:.4f}")
    return avg_loss

def main(args):
    # device and data
    device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
    transform  = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x + torch.zeros_like(x).uniform_(0., 1./256.)), #dequantization
        transforms.Normalize((0.,), (257./256.,)), #rescales to [0,1]

    ])

    if args.dataset == 'mnist':
        trainset = torchvision.datasets.MNIST(root='./data/MNIST',
            train=True, download=True, transform=transform)
        trainloader = torch.utils.data.DataLoader(trainset,
            batch_size=args.batch_size, shuffle=True, num_workers=0)
        testset = torchvision.datasets.MNIST(root='./data/MNIST',
            train=False, download=True, transform=transform)
        testloader = torch.utils.data.DataLoader(testset,
            batch_size=args.batch_size, shuffle=False, num_workers=0)
    elif args.dataset == 'fashion-mnist':
        trainset = torchvision.datasets.FashionMNIST(root='~/torch/data/FashionMNIST',
            train=True, download=True, transform=transform)
        trainloader = torch.utils.data.DataLoader(trainset,
            batch_size=args.batch_size, shuffle=True, num_workers=0)
        testset = torchvision.datasets.FashionMNIST(root='./data/FashionMNIST',
            train=False, download=True, transform=transform)
        testloader = torch.utils.data.DataLoader(testset,
            batch_size=args.batch_size, shuffle=False, num_workers=0)
    else:
        raise ValueError('Dataset not implemented')

    # model and optimizer
    mode = f'{args.flow_type}Flow' if args.use_flow else 'Vanilla'

    filename = '%s_' % args.dataset \
             + 'batch%d_' % args.batch_size \
             + 'mid%d_' % args.latent_dim \
             + mode + '_'

    vae = Model(latent_dim=args.latent_dim,device=device, use_flow=args.use_flow, flow_type=args.flow_type).to(device)
    optimizer = torch.optim.Adam(
        vae.parameters(), lr=args.lr)

    #TODO
    # train/test loop
    train_losses = []
    test_losses = []
    for epoch in range(args.epochs):
        train_loss = train(vae, trainloader, optimizer, epoch)
        train_losses.append(train_loss)
        test_loss = test(vae, testloader, filename, epoch)
        test_losses.append(test_loss)


    # plot and save the loss curve and json
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title(f'{args.dataset} - ELBO Loss Over Epochs')
    plt.legend()
    plt.savefig(f'{args.dataset}_loss_{mode}.jpg')

    loss_data = {
        "train": train_losses,
        "test": test_losses,
        "use_flow": args.use_flow,
        "flow_type": args.flow_type
    }
    with open(f"{filename}losses.json", "w") as f:
        json.dump(loss_data, f)

    # visualize the latent space with t-SNE
    visualize_latent_space(vae, testloader, device, use_flow=args.use_flow, flow_type=args.flow_type,
                       title=f'{args.flow_type} Flow-VAE' if args.use_flow else 'Vanilla VAE')

def visualize_latent_space(model, dataloader, device, use_flow, flow_type, title):
    # Compute and save a t-SNE projection of z (posterior sample).
    model.eval()
    zs = []
    labels = []
    with torch.no_grad():
        for i, (data, label) in enumerate(dataloader):
            data = data.to(device)
            _, _, _, _, _, zK = model(data)
            zs.append(zK.cpu())
            labels.append(label)
            if i >= 10:  # Limit to ~1000 samples
                break

    zs = torch.cat(zs, dim=0).numpy()
    labels = torch.cat(labels, dim=0).numpy()
    zs_2d = TSNE(n_components=2).fit_transform(zs)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(zs_2d[:, 0], zs_2d[:, 1], c=labels, cmap='tab10', s=10)
    plt.colorbar(scatter, ticks=range(10))
    plt.title(f't-SNE of Latent Space ({title})')
    plt.savefig(f"latent_tsne_{f'{flow_type}_flow' if use_flow else 'vanilla'}.png")
    plt.show()

if __name__ == '__main__':  # args parsing
    parser = argparse.ArgumentParser('')
    parser.add_argument('--dataset',
                        help='dataset to be modeled.',
                        type=str,
                        default='mnist')
    parser.add_argument('--batch_size',
                        help='number of images in a mini-batch.',
                        type=int,
                        default=128)
    parser.add_argument('--epochs',
                        help='maximum number of iterations.',
                        type=int,
                        default=100)
    parser.add_argument('--sample_size',
                        help='number of images to generate.',
                        type=int,
                        default=64)
    parser.add_argument('--latent-dim',
                        help='.',
                        type=int,
                        default=32)
    parser.add_argument('--lr',
                        help='initial learning rate.',
                        type=float,
                        default=3e-4)
    parser.add_argument('--use_flow',
                        help='Enable flow-based VAE',
                        type=bool,
                        default=True)
    parser.add_argument('--flow_type',
                    help='Type of flow: planar or radial or iaf',
                    type=str,
                    default='iaf')

    args = parser.parse_args()
    main(args)
