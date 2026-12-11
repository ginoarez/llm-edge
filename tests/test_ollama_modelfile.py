from recommender.ollama_modelfile import build_modelfile, gpu_layers_for


def test_modelfile_has_limits():
    mf = build_modelfile("some/model:Q4", num_ctx=8192, num_gpu=99)
    assert "FROM some/model:Q4" in mf
    assert "PARAMETER num_ctx 8192" in mf
    assert "PARAMETER num_gpu 99" in mf


def test_full_offload_when_it_fits():
    assert gpu_layers_for(vram_gb=8, model_gb=3.1) == 99


def test_partial_when_it_does_not_fit():
    assert gpu_layers_for(vram_gb=4, model_gb=6.5) < 99


def test_no_gpu():
    assert gpu_layers_for(vram_gb=0, model_gb=3.1) == 0
