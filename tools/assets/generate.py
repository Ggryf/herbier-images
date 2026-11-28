"""Génère les images du jeu avec un modèle open source (LCM Dreamshaper v7), sur processeur.

Utilisé par .github/workflows/assets.yml : chaque machine prend une part (--shard) des images.
Gratuit : aucun service en ligne, le modèle est téléchargé depuis Hugging Face.
  python tools/assets/generate.py --shard 0 --of 6 --out out
"""
import argparse, json, os, time
import torch
from diffusers import DiffusionPipeline
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--shard', type=int, default=0)
ap.add_argument('--of', type=int, default=1)
ap.add_argument('--out', default='out')
ap.add_argument('--only', default='')  # ids séparés par des virgules (pour refaire quelques images)
a = ap.parse_args()

cfg = json.load(open(os.path.join(os.path.dirname(__file__), 'prompts.json'), encoding='utf-8'))
assets = cfg['assets']
only = a.only.split(',') if a.only else cfg.get('only')
if only:
    keep = set(only)
    assets = [x for x in assets if x['id'] in keep]
assets = [x for i, x in enumerate(assets) if i % a.of == a.shard]
os.makedirs(os.path.join(a.out, 'raw'), exist_ok=True)
os.makedirs(os.path.join(a.out, 'final'), exist_ok=True)

torch.set_num_threads(os.cpu_count() or 2)
pipe = DiffusionPipeline.from_pretrained(cfg['model'], torch_dtype=torch.float32)
pipe.set_progress_bar_config(disable=True)
try:
    pipe.safety_checker = None
except Exception:
    pass

# Repeindre un dessin (« init ») : le modèle garde la composition et ajoute la matière peinte
i2i = None
def repaint(x, g):
    global i2i
    from diffusers import AutoPipelineForImage2Image
    if i2i is None:
        i2i = AutoPipelineForImage2Image.from_pipe(pipe)
    init = Image.open(os.path.join(os.path.dirname(__file__), x['init'])).convert('RGB').resize((x['w'], x['h']))
    return i2i(prompt=x['prompt'], image=init, strength=x.get('strength', 0.5), num_inference_steps=x.get('steps', 8),
               guidance_scale=cfg['guidance'], generator=g).images[0]

session = None
def cut_out(img):
    """Détoure l'objet (fond blanc → transparent) puis recadre au plus près."""
    global session
    from rembg import remove, new_session
    if session is None:
        session = new_session('isnet-general-use')
    out = remove(img, session=session)
    bbox = out.getbbox()
    if bbox:
        m = 6
        bbox = (max(0, bbox[0] - m), max(0, bbox[1] - m), min(out.width, bbox[2] + m), min(out.height, bbox[3] + m))
        out = out.crop(bbox)
    return out

def fit(img, size):
    img = img.copy()
    img.thumbnail((size, size), Image.LANCZOS)  # garde les proportions dans un carré de « size »
    return img

off = cfg.get('variant_offset', 0)  # numéro de la première variante (pour ne pas écraser une passe précédente)
for x in assets:
    for v, seed in enumerate(cfg['seeds'], start=off):
        t = time.time()
        g = torch.Generator('cpu').manual_seed(seed)
        img = repaint(x, g) if x.get('init') else pipe(prompt=x['prompt'], num_inference_steps=cfg['steps'], guidance_scale=cfg['guidance'],
                   width=x['w'], height=x['h'], generator=g).images[0]
        img.save(os.path.join(a.out, 'raw', f"{x['id']}-{v}.png"))
        if x['cut']:
            img = cut_out(img)
        img = fit(img, x['size'])
        img.save(os.path.join(a.out, 'final', f"{x['id']}-{v}.webp"), 'WEBP', quality=86, method=6)
        print(f"{x['id']}-{v} : {time.time() - t:.0f} s", flush=True)
