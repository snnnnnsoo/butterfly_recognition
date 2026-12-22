from PIL import Image, ImageEnhance, ImageOps


def prepare(path, saturation=1.0, resolution=224):
    with Image.open(path) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
    photo = ImageOps.pad(photo, (224, 224), color=(128, 128, 128))
    if saturation != 1:
        photo = ImageEnhance.Color(photo).enhance(saturation)
    if resolution < 224:
        photo = photo.resize((resolution, resolution), Image.Resampling.BILINEAR)
        photo = photo.resize((224, 224), Image.Resampling.BILINEAR)
    return photo
