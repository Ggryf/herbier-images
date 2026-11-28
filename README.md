# Herbier Enchanté — générateur d'images et de sons

Ce dépôt public ne sert qu'à **générer gratuitement** les images et les sons du jeu *L'Herbier Enchanté*
avec des modèles open source, sur les machines de GitHub Actions (gratuites et illimitées pour un dépôt public).
Le jeu lui-même est dans un dépôt privé : les images retenues y sont copiées à la main.

- **Images** : LCM Dreamshaper v7 (licences MIT et CreativeML OpenRAIL-M), détourage par rembg.
  Descriptions dans `tools/assets/prompts.json`, script `tools/assets/generate.py`, workflow `.github/workflows/assets.yml`.
  Une entrée avec `init` repeint un dessin de base (`tools/assets/init/`) au lieu de partir de rien.
- **Sons** : Stable Audio Open Small (Stability AI Community License). Il faut le secret `HF_TOKEN`
  (jeton Hugging Face d'un compte qui a accepté la licence du modèle). Workflow `.github/workflows/sons.yml`.

Pour générer : modifier `tools/assets/prompts.json` (ou `tools/sons/prompts.json`) sur `main`.
Les résultats arrivent dans `assets/gen/` (ou `assets/sons-gen/`) sur `main`.
Aucun service payant n'est utilisé.
