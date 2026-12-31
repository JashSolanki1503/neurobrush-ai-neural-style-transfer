import torch 
from torch.utils.data import DataLoader 
import torch.optim as optim 
from torchvision.utils import save_image

import argparse 
from pathlib import Path 
from utils.utils import * 
from utils.models import *

# processing bar tracking 
from tqdm import tqdm 


# here we want to controll some imp argument with terminal so that's why we use argparse module
def parse_arguments():

    # parser for argument tracking 
    parser = argparse.ArgumentParser()

    # content dataset location 
    parser.add_argument(
        "--content_dir",
        type = str,
        default = r"D:\Data_Science_Programe\PRIME_ApnaCollege_Programs\AI_Major_Projects\NST\content_dataset",
        help = "Location of content dataset"
    )

    # style dataset location 
    parser.add_argument(
        "--style_dir",
        type = str,
        default = r"D:\Data_Science_Programe\PRIME_ApnaCollege_Programs\AI_Major_Projects\NST\style_dataset",
        help = "Location of style dataset"
    )

    # VGG encoder location 
    parser.add_argument(
        "--vgg",
        type = str,
        default = r"D:\Data_Science_Programe\PRIME_ApnaCollege_Programs\AI_Major_Projects\NST\vgg_normalised.pth",
        help = "Location of pre-trained VGG"
    )

    # experiment directory location 
    parser.add_argument(
        "--experiment",
        type = str,
        default = "experiment1",
        help = "Name of experiment"
    )

    # image transformation settings 
    parser.add_argument(
        "--final_size",
        type = int,
        default = 256,
        help = "Size of final image"
    )

    parser.add_argument(
        "--content_size",
        type = int,
        default = 512,
        help = "Size of content image"
    )

    parser.add_argument(
        "--style_size",
        type = int,
        default = 512,
        help = "Size of style image"
    )

    parser.add_argument(
        "--crop",
        action = "store_true",
        default = True,
        help = "Crop image"
    )


    parser.add_argument(
        "--batch_size",
        type = int,
        default = 4,
        help = "Batch size"
    )

    parser.add_argument(
        "--lr",
        type = float,
        default = 1e-4,
        help = "Learning rate"
    )

    parser.add_argument(
        "--lr_decay",
        type = float,
        default = 5e-5,
        help = "Learning rate"
    )

    parser.add_argument(
        "--epochs",
        type = int,
        default = 2,
        help = "Number iteration of training loop to train the decoder model"
    )

    parser.add_argument(
        "--content_weight",
        type = float,
        default = 1.0,
        help = "Content Weight"
    )

    parser.add_argument(
        "--style_weight",
        type = float,
        default = 5,
        help = "Style Weight"
    )

    parser.add_argument(
        "--log_interval",
        type = int,
        default = 1,
        help = "Log interval"
    )

    parser.add_argument(
        "--save_interval",
        type = int,
        default = 2,
        help = "Save interval"
    )

    parser.add_argument(
        "--resume",
        action = "store_true",
        default = False,
        help = "Resume Training"
    )

    parser.add_argument(
        "--decoder_path",
        type = str,
        default = None,
        help = "Path to decoder checkpoint"
    )

    parser.add_argument(
        "--optimizer_path",
        type = str,
        default = None,
        help = "Path to optimizer checkpoint"
    )
    
    # with the help of parse_args over parser try to 
    # match user provided argument from the terminal with defined arguments 
    return parser.parse_args()

def main():

    # argument parsing from the terminal 
    args = parse_arguments()

    # device setting 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # create the experiment directory
    save_dir = Path("experiment") / args.experiment

    # parents = True means build parent folders in path if they not exist and make chain complete 
    save_dir.mkdir(exist_ok = True, parents = True)

    # save argument values inside one dedicated file 
    with open(save_dir / 'args.txt', "w") as f:

        # iterate over args and track the command and its defined values
        # here vars() method job is to create custom object into a plain python dictionary 
        for key, val in vars(args).items():
            f.write(f"{key} : {val}\n")

    # create transformation which we apply on the images 
    content_transform = get_transform(args.content_size, args.crop, args.final_size) 
    style_transform = get_transform(args.style_size, args.crop, args.final_size) 

    # Dataset creation for the training 

    # this dataset only defines whole dataset length and how can we access individual
    # element in dataset and which operation we want to apply those individual elements
    # and rest of batch creation, shuffle etc thing Dataloader handles already we only need 
    # to define patterns in dataset class only 
    content_dataset = ImageDataset(
        root = args.content_dir, 
        transform = content_transform
    )

    style_dataset = ImageDataset(
        root = args.style_dir,
        transform = style_transform
    )

    # Dataloader creation 
    content_dataloader = DataLoader(
        content_dataset,
        batch_size = args.batch_size,
        shuffle = True,
        pin_memory = True,

        # if when batch making some last elements not tie with batch so we will drop those elements
        drop_last = True 
    )

    style_dataloader = DataLoader(
        style_dataset,
        batch_size = args.batch_size,
        shuffle = True,
        pin_memory = True,
        drop_last = True
    )

    print(f"Number of batches in the content dataset : {len(content_dataloader)}")
    print(f"Number of batches in the style dataset : {len(style_dataloader)}")

    # load the encoder and decoder models
    encoder = VGGEncoder(args.vgg).to(device)
    decoder = Decoder().to(device)

    optimizer = optim.Adam(decoder.parameters(), lr = args.lr)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer = optimizer,
        lr_lambda = lambda epoch: 1.0 / (1.0 + args.lr_decay * epoch)
    )

    print("Training...")

    if args.resume:
        decoder.load_state_dict(torch.load(args.decoder_path))
        optimizer.load_state_dict(torch.load(args.optimizer_path))

    # loss function definition 
    mse_loss = torch.nn.MSELoss()

    # put encoder in evaluation mode becuase in NST encoder stay in only inference mode 
    encoder.eval()

    # for tracking the loss 
    running_loss = None
    running_content_loss = None
    running_style_loss = None 

    # training loop 
    for epoch in range(args.epochs):

        # new change turn decoder to train mode 
        decoder.train()

        # Pair content batches with style batches and display training progress.
        # the loop stops when the shorter DataLoader runs out of batches 
        progress_bar = tqdm(
            zip(content_dataloader, style_dataloader),
            total = min(len(content_dataloader), len(style_dataloader))
        )

        # reset the accumulated losses at the beginning of each epoch 
        running_loss = 0
        running_content_loss = 0
        running_style_loss = 0

        # train on individual batches 
        for content_batch, style_batch in progress_bar:

            # Move both batches to the selected device (GPU or CPU)
            # Basic image data shape : [batch_size, image_channel or image_features, height, width]
            # for now consider Content batch shape : (4, 3, 256, 256) 
            # Style batch shape : (4, 3, 256, 256)
            content_batch = content_batch.to(device)
            style_batch = style_batch.to(device)
    
            # Extract four levels of features from the content images with encoder model 
            # content_features is a tuple containing four tensors 
            # h1 => (4, 64, 256, 256)
            # h2 => (4, 128, 128, 128)
            # h3 => (4, 256, 64, 64)
            # h4 => (4, 512, 32, 32)
            content_features = encoder(content_batch)

            # similarly extract features of style images from encoder model 
            # style_features is a tuple containing four tensors 
            # h1 => (4, 64, 256, 256)
            # h2 => (4, 128, 128, 128)
            # h3 => (4, 256, 64, 64)
            # h4 => (4, 512, 32, 32)
            style_features = encoder(style_batch)

            # Select the last (deepest) feature tensor from both tuples
            # content_features[-1] => (4, 512, 32, 32)
            # style_features[-1] => (4, 512, 32, 32)

            # apply AdaIN to normalize the content features using the channel-wise mean and 
            # standard deviation of the style features
            # t (AdaIN target) shape : (4, 512, 32, 32)
            t = adaptive_instance_normalization(content_features[-1], style_features[-1])

            # Decode and upsample the AdaIN-transformed features into stylized RGB images 
            # Input shpae : (4, 512, 32, 32)
            # Output shape : (4, 3, 256, 256)
            g = decoder(t)

            # Extract four levels of features from the generated images
            # g_features is a tuple containing four tensors:
            # h1 => (4, 64, 256, 256)
            # h2 => (4, 128, 128, 128)
            # h3 => (4, 256, 64, 64)
            # h4 => (4, 512, 32, 32)
            g_features = encoder(g)

            # Calculate the content loss using the deepest feature tensors
            # g_features[-1] shape : (4, 512, 32, 32)
            # t shape : (4, 512, 32, 32)
            # Both tensors have matching shapes, so MSE compares their values
            # The content weight controls the contribution of this loss 
            # content_loss is a scaler (numerical) value 
            content_loss = mse_loss(g_features[-1], t) * args.content_weight

            # initialize the style_loss 
            style_loss = 0

            # Compare the generated and style features at all four encoder levels
            # zip() pairs the corrosponding feature tensors : 
            # Level 1 => (4, 64, 256, 256)
            # Level 2 => (4, 128, 128, 128)
            # Level 3 => (4, 256, 64, 64)
            # Level 4 => (4, 512, 32, 32)

            # for every image in batch we pair with those level by level features maps with their style and generated images
            for g_f, s_f in zip(g_features, style_features):

                # Calculate the channel-wise mean and standard deviation 
                # Spatial dimensions (H, W) reduced to (1, 1)

                # Level 1 : (4, 64, 256, 256) => (4, 64, 1, 1)
                # Level 2 : (4, 128, 128, 128) => (4, 128, 1, 1)
                # Level 3 : (4, 256, 64, 64) => (4, 256, 1, 1)
                # Level 4 : (4, 512, 32, 32) => (4, 512, 1, 1)

                # Each mean and standard deviation tensor has the same shape
                g_mean, g_std = calculate_mean_std(g_f)
                s_mean, s_std = calculate_mean_std(s_f)

                # Calculate the mean loss and standard deviation loss for the current feature level then add both to style_loss
                # Each MSE returns a scaler so style_loss remains a scaler 
                style_loss += mse_loss(g_mean, s_mean) + mse_loss(g_std, s_std)

            # apply weightage 
            style_loss = style_loss * args.style_weight

            # find total loss 
            loss = content_loss + style_loss

            # Clear the previous gradients before calculating new gradients 
            optimizer.zero_grad()

            # Calculate gradients of the total loss with respect to the trainable decoder parameters
            loss.backward()

            # Update the decoder parameters using the optimizer 
            optimizer.step()

            # Display the current total loss, content loss and style loss alongside the training progress bar 
            progress_bar.set_description(
                f"Loss: {loss.item():4f}, "
                f"Content Loss : {content_loss.item():4f}, "
                f"Style Loss : {content_loss.item():4f}"
            )

            # Accumulating the scaler loss values for the current epoch 
            running_loss += loss.item()
            running_style_loss += style_loss.item()
            running_content_loss += content_loss.item()

        # Update the learning-rate scheduler after completing the epoch 
        scheduler.step()

        # take average of loss per epochs 
        running_loss /= len(content_dataloader)
        running_content_loss /= len(content_dataloader)
        running_style_loss /= len(content_dataloader)

        # if we reach log_interval related epoch so we print this log with the help of progress bar
        if (epoch + 1) % args.log_interval == 0:
            tqdm.write(f"Iter {epoch + 1}: Loss: {running_loss:4f}, Content Loss: {running_content_loss:4f}, Style Loss: {running_style_loss:4f}")

        if (epoch + 1) % args.save_interval == 0:
            torch.save(decoder.state_dict(), save_dir / f'decoder_{epoch + 1}.pth')

            # we also need to save the oprimizer if we want to resume model training at specific epoch
            # becuase optimizer also track Momentum, Variance, Step count of weights of model which is crucial 
            # to reload while we want to resume training 
            torch.save(optimizer.state_dict(), save_dir / f'optimizer_{epoch + 1}.pth')

            with torch.no_grad():
                output = torch.cat([content_batch, style_batch, g], dim = 0)
                save_image(output, save_dir / f'output_{epoch + 1}.png', nrow = args.batch_size)

if __name__ == "__main__":
    main()
