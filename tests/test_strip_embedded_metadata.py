import io
import unittest

from PIL import Image

from training.bed_debris.strip_embedded_metadata import pixels_sha256, strip_jpeg


class StripEmbeddedMetadataTests(unittest.TestCase):
    def test_removes_jfif_and_exif_without_changing_pixels(self):
        source = io.BytesIO()
        exif = Image.Exif()
        exif[0x010E] = "private description"
        Image.new("RGB", (8, 8), (20, 80, 120)).save(source, format="JPEG", exif=exif)
        before = source.getvalue()
        after, removed = strip_jpeg(before)
        self.assertIn("APP0", removed)
        self.assertIn("APP1", removed)
        self.assertEqual(pixels_sha256(before), pixels_sha256(after))
        with Image.open(io.BytesIO(after)) as image:
            image.load()
            self.assertEqual(image.applist, [])
            self.assertEqual(image.info, {})


if __name__ == "__main__":
    unittest.main()
