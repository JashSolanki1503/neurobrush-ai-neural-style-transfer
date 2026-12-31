from torch.utils.data import Dataset 
import os 
from PIL import Image
from torchvision import transforms 

# define the helper Dataset class 
# this class indicate how to load and transform the image for the Dataloader
class ImageDataset(Dataset):

    def __init__(self, root, transform = None):
        super(ImageDataset, self).__init__()

        # root directory where dataset of images exist
        self.root = root

        # torchvision utility for image transformation applying purpose
        self.transform = transform

        # get the all files names inside the dataset root folder 
        self.files = list(os.listdir(self.root))

        # filter this files 
        self.files = [f for f in self.files if f.lower().endswith((".jpg", ".png", ".jpeg"))]

    # extract entire dataset length 
    def __len__(self):
        return len(self.files)

    # extract specific image inside the dataset 
    def __getitem__(self, idx):

        # extract the idxth image path 
        image_path = os.path.join(self.root, self.files[idx])

        # load image 
        image = Image.open(image_path).convert("RGB")

        # if transformation exist so apply 
        if self.transform:
            image = self.transform(image)

        return image

# transformation preparation 
def get_transform(size, crop, final_size):

    # define transform list 
    transform_list = []

    if size > 0:
        transform_list.append(transforms.Resize(size))

    if crop:
        transform_list.append(transforms.RandomCrop(final_size))
    else:
        transform_list.append(transforms.Resize(final_size))

    # add tensor conversion step 
    transform_list.append(transforms.ToTensor())

    return transforms.Compose(transform_list)

def adaptive_instance_normalization(content_features, style_features):
    # AdaIN(x, y) = σ(y) * ( (x - μ(x)) / σ(x) ) + μ(y)

    # Input feature dimensions: 
    # content_features: (4, 512, 32, 32)
    # style features: (4, 512, 32, 32)

    # Store the content feature dimensions 
    size = content_features.size()

    # Calculate channel-wise mean and std of style features 
    # style_mean: (4, 512, 1, 1)
    # style_std: (4, 512, 1, 1)
    style_mean, style_std = calculate_mean_std(style_features)

    # Calculate channel-wise mean and std of content features 
    # content_mean: (4, 512, 1, 1)
    # content_std: (4, 512, 1, 1)
    content_mean, content_std = calculate_mean_std(content_features)

    # Expand content statistics to match the original feature dimensions
    # (4, 512, 1, 1) => (4, 512, 32, 32)
    # Subtract contnet mean and divide by content standard deviation
    # The normalized content feature shape remains (4, 512, 32, 32)
    normalized_content_feature = (
        content_features - content_mean.expand(size)
    ) / content_std.expand(size)

    # Expand style statistics to match the original feature dimensions 
    # (4, 512, 1, 1) => (4, 512, 32, 32)

    # Apply style standard deviation and style mean to normalized content
    # Final AdaIN target shape: (4, 512, 32, 32)

    return (
        normalized_content_feature * style_std.expand(size) + style_mean.expand(size)
    )

def calculate_mean_std(features, eps = 1e-5):

    # Input feature shape : (Batch, Channels, Height, Width)
    # Example for VGG Level 1 : (4, 64, 256, 256)

    # Extract the dimensions of the input feature tensor 
    size = features.size()

    # Ensure that the input is a 4-dimensional tensor
    assert (len(size) == 4)

    # Extract batch_size and number of channels 
    # Example : batch_size = 4, channels = 64
    batch_size, channels = size[:2]


    # Reshape each channel's spatial feature map into a single sequence 
    # code : features.view(batch_size, channels, -1) here -1 means arrange rest of part
    # (4, 64, 256, 256) => (4, 64, 65536)

    # Calculate the mean across all spatial positions
    # dim = 2 defines access 65536 as 3rd dimension palce for this mean/std computations
    # (4, 64, 65536) => (4, 64)

    # Reshape the mean values for broadcasting 
    # (4, 64) => (4, 64, 1, 1)
    feature_mean = features.view(
        batch_size, channels, -1
    ).mean(dim = 2).view(batch_size, channels, 1, 1)


    # Reshape the feature tensor into spatial sequences 
    # (4, 64, 256, 256) => (4, 64, 65536)

    # Calculate population variance across spatial positions 
    # (4, 64, 65536) => (4, 64)

    # Add epsilon to improve numerical stability
    # here unbiased=False divides by N instead of N-1, calculating the exact slice 
    # variance standard for normalization layers.
    feature_var = features.view(
        batch_size, channels, -1
    ).var(dim = 2, unbiased = False) + eps 


    # Calculate standard deviation using the square root of variance 
    # (4, 64) => (4, 64)

    # Reshape standard deviation values for broadcasting 
    # (4, 64) => (4, 64, 1, 1)
    feature_std = feature_var.sqrt().view(
        batch_size, channels, 1, 1
    )

    # returns the channel-wise mean and std
    return feature_mean, feature_std