import datetime
import json

import numpy as np
import pytest

import cv2

import imgstore.util as ibu


def test_codec():
    c = ibu.ImageCodecProcessor()
    assert c.cv2_enum_to_code(cv2.COLOR_RGB2BGR) == 'cv_rgb'
    assert not c.check_code('foo')
    assert c.check_code('cv_bayerbg')

    bw = np.zeros((100, 100), np.uint8)
    color = c.convert_to_bgr(bw, 'cv_bayerbg')
    assert (color.ndim == 3) and (color.shape[2] == 3) and \
           (color.shape[0] == bw.shape[0]) and (color.shape[1] == bw.shape[1])

    c = ibu.ImageCodecProcessor.from_cv2_enum(cv2.COLOR_BayerRG2BGR)
    assert c.encoding == 'cv_bayerrg'

    c = ibu.ImageCodecProcessor.from_pylon_format('BayerBG')
    assert c.encoding == 'cv_bayerrg'


def test_json_encoder_fallbacks():
    # values that json and the numpy branch cannot encode, as found in motif extra data
    enc = ibu.JsonCustomEncoder()
    assert json.loads(enc.encode({'s': {3}})) == {'s': [3]}
    assert json.loads(enc.encode({'b': b'abc'})) == {'b': 'abc'}
    assert json.loads(enc.encode({'d': datetime.datetime(2026, 12, 2, 11, 30)})) == {'d': '2026-12-02T11:30:00'}
    assert json.loads(enc.encode({'c': 1 + 2j})) == {'c': [1.0, 2.0]}
    assert json.loads(enc.encode({'n': np.int64(4), 'a': np.arange(3)})) == {'n': 4, 'a': [0, 1, 2]}
    with pytest.raises(TypeError):
        enc.encode({'o': object()})


@pytest.mark.parametrize('datasets', ['audio, input', np.bytes_(b'audio, input')], ids=['str', 'bytes'])
def test_motif_extra_data_h5_attrs(tmpdir, datasets):
    h5py = pytest.importorskip('h5py')

    path = tmpdir.join('test.extra_data.h5').strpath
    with h5py.File(path, 'w') as f:
        # recnode's audio and mcc io backends write the attribute as a python str
        f.attrs['datasets'] = datasets
        f.create_group('audio').attrs['samplerate'] = 44100.0
        f.create_group('input').attrs['samplerate'] = 1000.0

    attrs = ibu.motif_extra_data_h5_attrs(path)
    assert attrs['_datasets'] == ['audio', 'input']
    assert attrs['audio'] == {'samplerate': 44100.0}
    assert attrs['input'] == {'samplerate': 1000.0}
