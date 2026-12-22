from training.train_timed import make_parser
from training.try_ideas import ideas, flags_for


def test_every_idea_differs_from_the_normal_run():
    parser = make_parser()
    normal = vars(parser.parse_args(flags_for("normal", "a.zip", "x", 1000, 0)))
    for name in ideas:
        if name == "normal":
            continue
        run = vars(parser.parse_args(flags_for(name, "a.zip", "x", 1000, 0)))
        changed = [k for k in run if run[k] != normal[k]]
        assert changed == ["start", "copy", "net"] if name.startswith("copy") else len(changed) == 1


def test_every_idea_gets_the_same_amount_of_training():
    parser = make_parser()
    for name in ideas:
        run = parser.parse_args(flags_for(name, "a.zip", "x", 1000, 3))
        assert run.max_steps == 1000
        assert run.seed == 3
