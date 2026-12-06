import numpy as np
import pandas as pd
import torch
from torch import nn
import timm
from torchvision.transforms import v2
from PIL import Image

USE_META = True
NUM_CLS = 7
HAM_SITE  = {'face':'head_neck','ear':'head_neck','scalp':'head_neck','neck':'head_neck',
             'abdomen':'torso','back':'torso','chest':'torso','trunk':'torso',
             'upper extremity':'upper','hand':'upper','lower extremity':'lower','foot':'lower',
             'acral':'acral','genital':'genital'}
ISIC_SITE = {'head/neck':'head_neck','anterior torso':'torso','posterior torso':'torso','lateral torso':'torso',
             'upper extremity':'upper','lower extremity':'lower','palms/soles':'acral','oral/genital':'genital'}
SITES = ['head_neck','torso','upper','lower','acral','genital','unknown']
SEXES = ['male','female','unknown']
META_DIM = 2 + len(SEXES) + len(SITES)

def shades_of_gray(a, p=6):
    x = a.astype(np.float32)
    illum = np.power(np.power(x, p).mean(axis=(0, 1)), 1.0 / p) + 1e-6
    illum = illum / np.linalg.norm(illum)
    return np.clip(x / (illum * np.sqrt(3.0)), 0, 255).astype(np.uint8)

def build_meta(df):
    age  = pd.to_numeric(df['age'], errors='coerce')
    miss = age.isna().values.astype(np.float32)
    agen = (age.fillna(50.0) / 100.0).values.astype(np.float32)
    sex  = df['sex'].fillna('unknown').astype(str).str.lower()
    sex  = sex.where(sex.isin(SEXES), 'unknown')
    site = df['site'].fillna('unknown').where(df['site'].isin(SITES), 'unknown')
    sex_oh  = np.stack([(sex == s).values for s in SEXES], 1).astype(np.float32)
    site_oh = np.stack([(site == s).values for s in SITES], 1).astype(np.float32)
    return np.concatenate([agen[:, None], miss[:, None], sex_oh, site_oh], 1)

class FusionNet(nn.Module):
    # image backbone (pooled features) [+ metadata MLP] -> linear classifier
    def __init__(self, backbone, drop, use_meta=USE_META):
        super().__init__()
        self.backbone, self.use_meta = backbone, use_meta
        f = backbone.num_features
        if use_meta:
            self.meta = nn.Sequential(nn.Linear(META_DIM, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(f + (64 if use_meta else 0), NUM_CLS))
    def forward(self, x, m):
        f = self.backbone(x)
        if self.use_meta: f = torch.cat([f, self.meta(m)], 1)
        return self.head(f)


LABELS = ['AKIEC','BCC','BKL','DF','MEL','NV','VASC']
NAMES = ['Actinic keratoses and intraepithelial carcinoma','Basal cell carcinoma','Benign keratosis-like lesions','Dermatofibroma','Melanoma','Melanocytic nevi','Vascular lesions']

def load_model(path):
    backbone = timm.create_model('vit_base_patch16_224.augreg_in21k_ft_in1k',
                                 pretrained=False, num_classes=0, drop_rate=0., drop_path_rate=.1)
    model = FusionNet(backbone, .2)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return model.eval().to(device), device, timm.data.resolve_data_config({}, model=backbone)

def prepare(image):
    rgb = image.convert('RGB').resize((320,320), Image.Resampling.BICUBIC)
    corrected = shades_of_gray(np.asarray(rgb))
    chw = torch.from_numpy(corrected).permute(2,0,1).contiguous()
    return v2.Resize((224,224), antialias=True)(chw)

@torch.inference_mode()
def classify(bundle, pixels, age, sex, site, tta):
    model, device, config = bundle
    x = v2.Normalize(config['mean'], config['std'])(pixels.float()/255).unsqueeze(0).to(device)
    row = pd.DataFrame([dict(age=age, sex=sex, site=HAM_SITE.get(site,'unknown'))])
    m = torch.from_numpy(build_meta(row)).to(device)
    views = [x]
    if tta:
        views = [torch.rot90(x,k,(2,3)).flip(3) if flip else torch.rot90(x,k,(2,3))
                 for k in range(4) for flip in (False,True)]
    with torch.autocast('cuda', dtype=torch.float16, enabled=device.type=='cuda'):
        scores = torch.stack([model(view,m).float().softmax(1) for view in views]).mean(0)
    if scores.shape != (1,7) or not scores.isfinite().all() or not torch.isclose(scores.sum(),torch.ones((),device=device)):
        raise ValueError('Invalid model output.')
    return scores[0].cpu().numpy()
