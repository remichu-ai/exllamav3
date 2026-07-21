from exllamav3.generator.generator import Generator


class _RewindModule:

    def __init__(self):
        self.calls = []

    def rewind_speculative(self, num_tokens):
        self.calls.append(num_tokens)


class _Model:

    def __init__(self, modules):
        self.modules = modules
        self.iterations = 0

    def __iter__(self):
        self.iterations += 1
        return iter(self.modules)


def test_speculative_rewind_module_walk_is_cached_for_target_and_draft():
    target_rewind = _RewindModule()
    draft_rewind = _RewindModule()
    generator = object.__new__(Generator)
    generator.model = _Model([object(), target_rewind])
    generator.draft_model = _Model([draft_rewind, object()])

    generator.rewind_target_model(2)
    generator.rewind_target_model(1)
    generator.rewind_mtp_draft_model(2)
    generator.rewind_mtp_draft_model(1)

    assert generator.model.iterations == 1
    assert generator.draft_model.iterations == 1
    assert target_rewind.calls == [2, 1]
    assert draft_rewind.calls == [2, 1]


def test_zero_rewind_does_not_walk_model():
    generator = object.__new__(Generator)
    generator.model = _Model([])

    generator.rewind_target_model(0)

    assert generator.model.iterations == 0
