"""Read-only check that every protected upstream evaluator/simulator is intact."""
import hashlib
import json
import subprocess
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root/'release/evaluation_unchanged.json').read_text())
    failures = []
    for name, expected in manifest['protected_sha256'].items():
        path = root/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append(name)
    changed = subprocess.check_output(
        ['git', 'diff', '--name-only', manifest['base_commit'], '--'], cwd=root, text=True,
    ).splitlines()
    allowed = {
        '.gitignore', 'README.md', 'simplememvla/model/configuration_simplememvla.py',
        'simplememvla/model/dit_action_head.py', 'simplememvla/model/modeling_simplememvla.py',
    }
    additions = json.loads((root/'release/publication_files.json').read_text())['allowed_added_files']
    allowed.update(additions)
    unrelated = set(changed)-allowed
    if failures or unrelated:
        raise SystemExit(f'Protected or unrelated files changed: hash_failures={failures}; unrelated={sorted(unrelated)}')
    report = {
        'base_commit': manifest['base_commit'],
        'protected_files': len(manifest['protected_sha256']),
        'protected_files_unchanged': True,
        'changed_tracked_files': changed,
    }
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
