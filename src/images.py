from PIL import Image, ImageEnhance, ImageOps


def prepare(path, saturation=1.0, resolution=224):
    with Image.open(path) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
    # Вписываем весь кадр в квадрат без растяжения. Пустое место заполняем серым.
    photo = ImageOps.pad(photo, (224, 224), color=(128, 128, 128))
    if saturation != 1:
        photo = ImageEnhance.Color(photo).enhance(saturation)
    if resolution < 224:
        # После потери деталей сеть всё равно получает привычные 224 x 224.
        photo = photo.resize((resolution, resolution), Image.Resampling.BILINEAR)
        photo = photo.resize((224, 224), Image.Resampling.BILINEAR)
    return photo
