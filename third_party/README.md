# Third Party Dependencies

Place external libraries and dependencies here.

## Examples

- External research code
- Custom CUDA extensions
- Forked repositories
- Non-pip installable packages

## Usage

```bash
# Clone external repos here
cd third_party
git clone https://github.com/some/external-repo.git

# Install if needed
cd external-repo
pip install -e .
```

## Git Submodules (Optional)

You can also use git submodules:

```bash
git submodule add https://github.com/some/external-repo.git third_party/external-repo
```
