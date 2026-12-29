import base64
import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import text_ocr


def image_payload(text=True):
    image=Image.new('RGB',(200,90),'white')
    if text: ImageDraw.Draw(image).rectangle((30,20,45,70),fill='black')
    output=io.BytesIO(); image.save(output,format='PNG')
    return base64.b64encode(output.getvalue()).decode()


class FakeReader:
    def recognize(self,image,**kwargs):
        return [([[0,0],[20,0],[20,40],[0,40]],'A12',0.8)]

    def readtext(self,image,**kwargs):
        return [([[0,0],[20,0],[20,40],[0,40]],'Hello',0.9),
                ([[25,0],[50,0],[50,40],[25,40]],'42',0.8)]


class TextOCRTests(unittest.TestCase):
    def test_finetuned_api_requires_completed_evaluation(self):
        import api
        from fastapi import HTTPException
        with patch.object(text_ocr,'model_status',return_value={'finetuned_ready':False}):
            with self.assertRaises(HTTPException) as caught:
                api.ocr_recognize(api.TextImage(image_base64=image_payload(),engine='finetuned'))
        self.assertEqual(caught.exception.status_code,503)

    def test_word_ctc_decoding_and_shape(self):
        class FakeSession:
            def run(self, outputs, feed):
                self.pixels = feed['image']
                indices = [0,0,2,0,1,1,2] # blank class 2 separates repeated A
                scores = np.full((len(indices),1,3),-20,dtype=np.float32)
                for i,index in enumerate(indices): scores[i,0,index]=1
                return [scores]
        session = FakeSession()
        image = text_ocr.read_image(image_payload())
        result = text_ocr.recognize_word(image,session,['A','B'])
        self.assertEqual(result,'AAB')
        self.assertEqual(session.pixels.shape,(1,1,32,128))

    def test_character_restrictions_are_opt_in(self):
        class RecordingReader(FakeReader):
            options = []
            def recognize(self, image, **kwargs):
                self.options.append(kwargs)
                return super().recognize(image, **kwargs)
        reader = RecordingReader()
        with patch.object(text_ocr,'get_reader',return_value=reader):
            text_ocr.recognize(image_payload(), 'canvas')
            text_ocr.recognize(image_payload(), 'canvas', 'letters')
            text_ocr.recognize(image_payload(), 'canvas', 'numbers')
        self.assertNotIn('allowlist',reader.options[0])
        self.assertIn('I',reader.options[1]['allowlist'])
        self.assertNotIn('|',reader.options[1]['allowlist'])
        self.assertEqual(reader.options[2]['allowlist'],'0123456789')

    def test_canvas_path_and_upload_path(self):
        with patch.object(text_ocr,'get_reader',return_value=FakeReader()):
            drawn=text_ocr.recognize(image_payload(),'canvas')
            uploaded=text_ocr.recognize(image_payload(),'upload')
        self.assertEqual(drawn['text'],'A12')
        self.assertEqual(uploaded['text'],'Hello 42')
        self.assertEqual(len(uploaded['segments']),2)

    def test_blank_and_invalid_images_rejected(self):
        with self.assertRaises(ValueError): text_ocr.read_image(image_payload(False))
        with self.assertRaises(ValueError): text_ocr.read_image('not base64!')


if __name__=='__main__': unittest.main()
