import numpy as np
import pytest

from sgt.model import BASE, IGNORE, load_processor, prompt_ids, published_name, target_ids, training_batch

pytestmark = pytest.mark.skipif(
    not (BASE / "tokenizer.json").exists(), reason="the base model is not downloaded"
)


@pytest.fixture(scope="module")
def processor():
    return load_processor()


def test_prompt_is_the_one_the_processor_builds(processor):
    request = processor.apply_transcription_request(np.zeros(16_000, dtype=np.float32), language="de")
    assert prompt_ids(processor.tokenizer, "de") == request["decoder_input_ids"][0].tolist()


def test_labels(processor):
    tokenizer = processor.tokenizer
    inputs, labels = target_ids(tokenizer, "Grüezi zusammen.", "de")
    prompt = prompt_ids(tokenizer, "de")
    assert inputs[: len(prompt)] == prompt
    assert labels[: len(prompt) - 1] == [IGNORE] * (len(prompt) - 1)
    learnt = labels[len(prompt) - 1 :]
    assert learnt[-1] == tokenizer.eos_token_id
    assert tokenizer.decode(learnt[:-1]).strip() == "Grüezi zusammen."
    # each label is the input of the next position
    assert labels[len(prompt) - 1 : -1] == inputs[len(prompt) :]


def test_batch_equals_the_processors_own_labels(processor):
    """Transformers builds labels from a conversation that ends with the transcript: ours must be the same."""
    texts = ["Ja.", "Das Parlament stimmt dem Antrag zu, mit 72 zu 30 Stimmen."]
    audio = [np.random.default_rng(n).normal(0, 0.1, 16_000 * (n + 1)).astype(np.float32) for n in range(2)]
    prompts = processor.apply_transcription_request(audio, language="de", tokenize=False)
    complete = [prompt + text + "<|endoftext|>" for prompt, text in zip(prompts, texts, strict=True)]
    theirs = processor(audio=audio, text=complete, output_labels=True)
    ours = training_batch(processor, audio, texts, "de")
    for key in ("input_features", "attention_mask", "labels"):
        assert np.allclose(ours[key].numpy(), theirs[key].numpy()), key
    # after its end token a shorter transcript is padded, and there the processor's input is not the same padding;
    # those positions have no label, and the decoder looks only backwards
    end = len(prompt_ids(processor.tokenizer, "de")) - 1
    counts = ours["labels"] != IGNORE
    counts[:, :end] = True
    assert (ours["decoder_input_ids"][counts] == theirs["decoder_input_ids"][counts]).all()


def test_saved_names_are_the_base_models():
    assert published_name("model.encoder.layers.0.x") == "encoder.layers.0.x"
    assert published_name("aux_ctc.heads.0.x") == "aux_ctc.heads.0.x"


def test_each_clip_can_have_its_own_language(processor):
    audio, texts = [np.zeros(16_000, dtype=np.float32)] * 2, ["Ja.", "Oui."]
    batch = training_batch(processor, audio, texts, ["de", "fr"])
    for row, language in enumerate(("de", "fr")):
        prompt = prompt_ids(processor.tokenizer, language)
        assert batch["decoder_input_ids"][row, : len(prompt)].tolist() == prompt
