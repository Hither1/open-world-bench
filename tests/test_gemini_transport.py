"""--transport gemini in the long-task runners: Gemini CLI client, labelling, retries and CLI limits."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from owb.bench import campaign_runner, probe_runner
from owb.bench.baselines.gemini_policy import GeminiClient, GeminiPolicyError
from owb.env.wildlands_reference import WildlandsReferenceEnv
from owb.scripts.wildlands_model import run

MODEL = 'gemini-4-argon'


@pytest.fixture
def account(tmp_path):
    path = tmp_path / '.gemini'
    path.mkdir()
    (path / 'google_accounts.json').write_text(json.dumps(dict(active='test@example.com', old=[])))
    (path / 'oauth_creds.json').write_text('credentials must not be read')
    return path


@pytest.fixture(autouse=True)
def blank_frames(monkeypatch):
    # Synthetic diagnostic images avoid rendering cost in the harness test.
    monkeypatch.setattr(WildlandsReferenceEnv, 'render', lambda _: np.zeros((180, 320, 3), np.uint8))


def action(**changes):
    out = dict(move=[0, 0], look=[0, 0], vector=[0, 0, 0], buttons=[], command='inspect',
               target=1, slot=0, ingredients=[0] * 5, repeat=1)
    out.update(changes)
    return out


def cli_result(payload):
    result = dict(session_id='gemini-session', response=json.dumps(payload), stats=dict(
        models={MODEL: dict(tokens=dict(prompt=100, candidates=30, thoughts=20))}, tools=dict(totalCalls=0)))
    return SimpleNamespace(returncode=0, stdout=json.dumps(result), stderr='')


def gemini(account, monkeypatch, outcomes):
    """A real GeminiClient whose CLI subprocess is replaced by scripted outcomes."""
    outcomes, calls = iter(outcomes), []

    def fake_cli(command, **kwargs):
        calls.append(command)
        outcome = next(outcomes)
        if isinstance(outcome, BaseException): raise outcome
        return outcome

    monkeypatch.setattr('owb.bench.baselines.gemini_policy._run_cli', fake_cli)
    return GeminiClient(account, account_email='test@example.com', executable='python'), calls


def test_campaign_episode_is_labelled_and_replays(tmp_path, account, monkeypatch):
    client, calls = gemini(account, monkeypatch, [cli_result(action())])
    output = tmp_path / 'episode'
    result = run('a', output, client, model=MODEL, effort='low', max_calls=1, max_actions=1, transport='gemini')
    assert result['milestones_completed'] == 1 and result['stop_reason'] == 'model_decision_limit'
    assert result['input_tokens'] == 100 and result['output_tokens'] == 50
    config = json.loads((output / 'config.json').read_text())
    assert config['transport'] == 'gemini' and config['model'] == MODEL
    assert config['output_token_limit_enforced'] is True
    assert 'owb/bench/baselines/gemini_policy.py' in config['sources']
    assert json.loads((output / 'verification.json').read_text())['replay_verified']
    assert calls[0][calls[0].index('--model') + 1] == MODEL


def test_transient_gemini_timeout_retries_within_the_budget(tmp_path, account, monkeypatch):
    import subprocess
    client, calls = gemini(account, monkeypatch,
                           [subprocess.TimeoutExpired('gemini', 1), cli_result(action(command='none'))])
    output = tmp_path / 'episode'
    result = run('a', output, client, model=MODEL, effort='low', max_calls=2, transport='gemini')
    assert len(calls) == 2 and result['model_decisions'] == 2 and result['primitive_actions'] == 1
    error = json.loads((output / 'responses' / '0001-error.json').read_text())
    assert error == dict(type='GeminiPolicyError', reason='Gemini decision timed out')


def test_gemini_usage_limit_stops_unscored_and_can_resume(tmp_path, account, monkeypatch):
    limited = cli_result(action())
    limited.returncode, limited.stdout = 1, json.dumps(dict(error='Quota exceeded for this account'))
    client, _ = gemini(account, monkeypatch, [cli_result(action()), limited])
    first = tmp_path / 'first'
    stopped = run('a', first, client, model=MODEL, effort='low', max_calls=3, transport='gemini')
    assert stopped['stop_reason'] == 'inference_or_interface_error'
    assert stopped['failure'] == dict(type='GeminiPolicyError', code='usage_limit', http_status=None,
                                      reason='Gemini account usage limit reached')
    client, _ = gemini(account, monkeypatch, [cli_result(action(command='none'))])
    resumed = run('a', tmp_path / 'resumed', client, model=MODEL, effort='low', max_calls=3,
                  transport='gemini', resume_source=first)
    assert resumed['model_decisions'] == 3 and resumed['milestones_completed'] == 1


def test_wrong_account_stops_before_inference(tmp_path, account, monkeypatch):
    client, calls = gemini(account, monkeypatch, [])
    (account / 'google_accounts.json').write_text(json.dumps(dict(active='someone@example.com')))
    result = run('a', tmp_path / 'episode', client, model=MODEL, effort='low', max_calls=1, transport='gemini')
    assert result['failure']['code'] == 'account_mismatch' and not calls


@pytest.mark.parametrize('module', [campaign_runner, probe_runner])
@pytest.mark.parametrize('extra,message', [
    (['--model', 'gpt-6.1-sol'], 'needs a Gemini model'),
    (['--effort', 'xhigh'], 'low, medium or high'),
    (['--no-email'], 'requires --gemini-account-email'),
    (['--wrong-home'], 'must be the .gemini directory'),
    (['--missing-cli'], 'Gemini preflight failed'),
])
def test_cli_rejects_bad_gemini_settings_before_any_episode(tmp_path, account, monkeypatch, capsys,
                                                             module, extra, message):
    home = tmp_path / 'profile' if '--wrong-home' in extra else account
    argv = ['runner', '--output', str(tmp_path / 'out'), '--transport', 'gemini', '--account-home', str(home),
            '--gemini-executable', 'definitely-not-installed-gemini' if '--missing-cli' in extra else 'python']
    if '--no-email' not in extra: argv += ['--gemini-account-email', 'test@example.com']
    argv += [a for a in extra if not a.startswith(('--no-', '--wrong-', '--missing-'))]
    if '--model' not in argv: argv += ['--model', MODEL]
    if module is probe_runner: argv += ['--family', sorted(probe_runner.FAMILIES)[0]]
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit):
        module.main()
    assert message in capsys.readouterr().err
    assert not (tmp_path / 'out').exists()
