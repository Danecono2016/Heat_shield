from huggingface_hub import hf_hub_download
from fastai.learner import load_learner
from PIL import Image

model_path = hf_hub_download(
    repo_id="espejelomar/fastai-pet-breeds-classification",
    filename="model.pkl"
)

model = load_learner(model_path)

img = Image.open("dog.jpg")

prediction = model.predict(img)

print(prediction)