import json
import os.path as osp

import numpy as np
import numpy.random as random
import torch
from fvcore.nn import FlopCountAnalysis, parameter_count_table
from imagebind import data
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType
from tqdm import tqdm


def getI2TR1Accuary(prob):
	temp = prob.detach().cpu().numpy()
	temp = np.argsort(temp, axis = 1)
	count = 0
	for i in range(prob.shape[0]):
		if temp[i][prob.shape[1] - 1] == i:
			count += 1
	acc = count / prob.shape[0]
	return acc


text_list = []
ori_image = []
sketch_image = []

device = "cuda:5" if torch.cuda.is_available() else "cpu"

# Instantiate model
model = imagebind_model.imagebind_huge(pretrained = 'imagebind_huge.pth')
model.eval()
model.to(device)
tensor = []
tensor.append(torch.rand(1, 3, 224, 224))
input2 = {
	# ModalityType.TEXT: data.load_and_transform_text(text_list, device),
	ModalityType.VISION: data.load_and_transform_vision_data(tensor, device),
}

pair = json.load(open('imagenet/200-original-long.json', 'r'))
other = json.load(open('imagenet/200-original-sketch-0-10.json', 'r'))
acc = []
for i in tqdm(range(0, 10)):
	for j in range(64):
		index = random.randint(0, len(pair))
		# text_list.append(pair[index]['caption'])
		ori_image.append(osp.join('imagenet/imagenet-p/train/', pair[index]['image_path']))
		sketch_image.append(osp.join('imagenet/imagenet-sketch/', other[index]['sketch_image']))
	input1 = {
		# ModalityType.TEXT: data.load_and_transform_text(text_list, device),
		ModalityType.VISION: data.load_and_transform_vision_data(ori_image, device),
	}
	input2 = {
		# ModalityType.TEXT: data.load_and_transform_text(text_list, device),
		ModalityType.VISION: data.load_and_transform_vision_data(sketch_image, device),
	}

	with torch.no_grad():
		embeddings1 = model(input1)
		embeddings2 = model(input2)

	# prob = torch.softmax(embeddings1[ModalityType.VISION] @ embeddings1[ModalityType.TEXT].T, dim=-1)
	prob = torch.softmax(embeddings1[ModalityType.VISION] @ embeddings2[ModalityType.VISION].T, dim = -1)

	acc.append(getI2TR1Accuary(prob))

r1 = sum(acc) / len(acc)
print(r1)

# print(
#     "Vision x Text: ",
#     torch.softmax(embeddings[ModalityType.VISION] @ embeddings[ModalityType.TEXT].T, dim=-1),
# )
# print(
#     "Audio x Text: ",
#     torch.softmax(embeddings[ModalityType.AUDIO] @ embeddings[ModalityType.TEXT].T, dim=-1),
# )
# print(
#     "Vision x Audio: ",
#     torch.softmax(embeddings[ModalityType.VISION] @ embeddings[ModalityType.AUDIO].T, dim=-1),
# )
