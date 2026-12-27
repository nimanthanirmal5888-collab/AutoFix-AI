AUTOFIX AI - PROFILE AVATAR UPDATE

Included:
- Circular default user avatar matching the dark blue AutoFix AI design.
- Optional JPG, PNG or WEBP profile photo upload (maximum 3 MB).
- Live photo preview before saving.
- Profile details and photo path saved in SQLite.
- Existing profile fields and PDF report integration retained.

INSTALLATION
1. Stop the Flask application.
2. Back up your AutoFix-AI project folder and autofix_history.db.
3. Extract the contents of this ZIP over your existing AutoFix-AI project folder, preserving folders and allowing files to be replaced.
4. Keep your existing .env and autofix_history.db files. They are intentionally not included in this update ZIP.
5. Install Pillow if it is not already installed: pip install Pillow
6. Start the app and open http://127.0.0.1:5000/profile

The database update adds the photo_path column automatically and preserves existing diagnosis history. Uploaded images are stored under static/uploads/profile/. The profile is a single local profile for this app installation; it does not use login or separate user accounts.
