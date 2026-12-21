import os
import gzip
from engine.vault import encrypt_vault_bytes, decrypt_vault_bytes

def test_vault_cycle():
    print("Testing vault encryption/decryption cycle...")
    plaintext = b"Hello, this is a test vault payload! " * 10
    passphrase = "strong-test-password"
    
    try:
        blob = encrypt_vault_bytes(plaintext, passphrase)
        print(f"Encrypted blob size: {len(blob)} bytes")
        
        decrypted = decrypt_vault_bytes(blob, passphrase)
        if decrypted == plaintext:
            print("SUCCESS: Plaintext recovered perfectly.")
        else:
            print(f"FAILURE: Mismatch. Got {len(decrypted)} bytes, expected {len(plaintext)}")
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_vault_cycle()