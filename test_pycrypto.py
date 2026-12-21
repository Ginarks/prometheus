try:
    from Cryptodome.Cipher import AES
    print("Import successful")
    # Test GCM
    key = b'\x00' * 32
    nonce = b'\x00' * 12
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    cipher.update(b"test")
    ct, tag = cipher.encrypt_and_digest(b"test")
    print("GCM successful")
except Exception as e:
    print(f"Error: {e}")