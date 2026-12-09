"""cli.py: the test split cannot be scored through the CLI (hard rule 4)."""

import pytest

from vocdet.cli import CLI_SPLITS, main


@pytest.mark.parametrize("command", [["eval"], ["errors", "--out-dir", "unused"]])
def test_eval_and_errors_reject_the_test_split(
    command: list[str], capsys: pytest.CaptureFixture
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main([*command, "--pred", "unused.json", "--split", "test"])
    assert exit_info.value.code == 2  # argparse usage error, before any file is read
    assert "invalid choice: 'test'" in capsys.readouterr().err


def test_only_train_and_val_are_offered() -> None:
    assert CLI_SPLITS == ("train", "val")
