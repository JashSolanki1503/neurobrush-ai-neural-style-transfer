import os 
import torch 

from flask import Flask, render_template, request, url_for, send_from_directory

# for define the form blueprint
from flask_wtf import FlaskForm

from flask_bootstrap import Bootstrap

# if we have some unappropriate filename so this utility correct this
from werkzeug.utils import secure_filename

# Form fields which we use in FlaskForm blureprint define time 
from wtforms import FileField, SubmitField, FloatField, HiddenField
from wtforms.validators import InputRequired
from werkzeug.serving import run_simple

from PIL import Image
from torchvision import transforms

from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization


# create the flask app 
app = Flask(__name__)
app.config["SECRET_KEY"] = "supersecretkey"
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["ALLOWED_EXTENSIONS"] = {"png", "jpg", "jpeg"}

# initialize the flask bootstrap extension
# it helps you use Bootstrap styling and components in your Flask templates (index.html)
Bootstrap(app)

# if not folder exist so create it 
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok = True)

# define the upload form format which reused inside the HTML 
class UploadForm(FlaskForm):
    content = FileField("Content Image")
    style = FileField("Style Image")
    content_path = HiddenField()
    style_path = HiddenField()
    alpha = FloatField("Alpha", default = 1.0)
    submit = SubmitField("Transfer Style")

# Configure the device 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
encoder = VGGEncoder("./trained_models/vgg_normalised.pth").to(device)

decoder = Decoder().to(device)
decoder.load_state_dict(
    torch.load(
        "./trained_models/decoder_final.pth",
        map_location = device,
        weights_only = True
    )
)

encoder.eval()
decoder.eval()

# defines allowed file functionality 
def allowed_file(filename):

    # inside rsplit(, 1) 1 defines how many times we need to split here we define 1 time so we get two parts
    # 
    return '.' in filename and \
    filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# style transfer method 
def style_transfer(content_image, style_image, encoder, decoder, alpha, device):

    # get the content transfrom utility 
    content_transform = transforms.Compose([
        transforms.Resize(256), # 512
        transforms.ToTensor()
    ])

    # get teh style transform utlity 
    style_transform = transforms.Compose([
        transforms.Resize(256), # 512 
        transforms.ToTensor()
    ])

    # apply transformation to the images and add one more dimension which required decoder and encoder
    # before dimensions (3, 512, 512) after transformation (1, 3, 512, 512)
    # unsqueeze(0) add one more dimension, 0 define first position 
    content_image = content_transform(
        content_image
    ).unsqueeze(0).to(device)

    style_image = style_transform(
        style_image
    ).unsqueeze(0).to(device)

    # apply AdaIN apporch on the images and get the stylized images 
    with torch.no_grad():

        # here is_test returns last dimensions h4 from encoder 
        content_features = encoder(content_image, is_test = True)

        style_features = encoder(style_image, is_test = True)

        # pass images through AdaIN layer 
        stylized_features = adaptive_instance_normalization(content_features, style_features)

        # set the concentration of content_image and style_image inside the final_image 
        stylized_features = alpha * stylized_features + (1 - alpha) * content_features

        # upsample / reset the final stylized_image 
        stylized_image = decoder(stylized_features)

    return stylized_image

# save image utlity 
def save_image(image, path):

    # transfer image tensor from GPU memory to the CPU memory 
    # if we set tensor on GPU 
    # clone() used to copy the image to preserve its original copy 
    image = image.cpu().clone()

    # reduce one dimension
    # (1, 3, 256, 256) => (3, 256, 256)
    image = image.squeeze(0)

    # if image pixcel value exceeded 1 or below the 0 so consistant it 
    # which is very useful and pytorch generally normalize image tensor (-255, 255) to (0, 1)
    image = image.clamp(0, 1)

    image = transforms.ToPILImage()(image)

    # save the image in provided path 
    image.save(path)

@app.route('/', methods = ["GET", "POST"])
def index():

    # create teh instance of the form 
    # when we create this form utiliry so that case it auto check the data 
    # which comes from frontend with the help of request flask method 
    form = UploadForm()

    result_image = None
    content_filename = None
    style_filename = None
    error = None

    # if we send the POST request 
    # if we submit the form in frontend side 
    if form.validate_on_submit():

        # form.content.data => access content image 
        # form.content.data.filename => access content filename 
        if form.content.data and form.content.data.filename:
            if allowed_file(form.content.data.filename):

                # if filename consist the some abnormality so we consistant it with 
                # the help of the secure_filename, it returns corrected filename
                content_filename = secure_filename(
                    form.content.data.filename
                )

                # save the content image in desire upload folder 
                form.content.data.save(
                    os.path.join(app.config["UPLOAD_FOLDER"], content_filename)
                )

                form.content_path.data = content_filename

        else:
            content_filename = form.content_path.data

        # style image data stroing 
        if form.style.data and form.style.data.filename:

            if allowed_file(form.style.data.filename):
                style_filename = secure_filename(form.style.data.filename)

                # save the style image 
                form.style.data.save(
                    os.path.join(app.config["UPLOAD_FOLDER"], style_filename)
                )

                form.style_path.data = style_filename

        else:
            style_filename = form.style_path.data


        # if we have valid content and style files 
        if content_filename and style_filename:

            content_path = os.path.join(app.config["UPLOAD_FOLDER"], content_filename)
            style_path = os.path.join(app.config["UPLOAD_FOLDER"], style_filename)

            try:

                # extract the uploaded content and style image 
                content_image = Image.open(content_path).convert('RGB')
                style_image = Image.open(style_path).convert('RGB')

                # extract the alpha parameter
                alpha = float(form.alpha.data)

                # get the stylized image 
                stylized_image = style_transfer(
                    content_image = content_image,
                    style_image = style_image,
                    encoder = encoder,
                    decoder = decoder,
                    alpha = alpha,
                    device = device
                )

                result_filename = "stylized_" + content_filename
                result_path = os.path.join(app.config["UPLOAD_FOLDER"], result_filename)

                # save the stylized resultant image 
                save_image(stylized_image, result_path)

                result_image = result_filename

            except Exception as e:
                error = str(e)

    # if we send the GET request to get the HTML content 
    else:

        if not content_filename:
            error = "Please upload content image"
        if not style_filename:
            error = "Please upload style image"

    return render_template(
        'index.html',
        form = form,
        result_image = result_image,
        content_image = content_filename,
        style_image = style_filename,
        error = error
    )

@app.route('/uploads/<filename>')
def send_image(filename):
    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )

@app.route('/examples/<path:filename>')
def send_example(filename):
    return send_from_directory(
        'assets/examples',
        filename
    )

if __name__ == "__main__":

    run_simple(
        'localhost',
        5000,
        app,
        use_reloader = True,
        use_debugger = True
    )