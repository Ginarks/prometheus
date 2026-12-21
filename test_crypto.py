from cryptography.hazmat.primitives.ciphers.aead import AESGCM
try:
    print('Import successful')
    AESGCM(b'\x00' * 32)
    print('Instantiation successful')
except Exception as e:
    print(f'Error: {e}')