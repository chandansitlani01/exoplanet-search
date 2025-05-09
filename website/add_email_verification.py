from flask import Flask
from flask_sqlalchemy import SQLAlchemy
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from app import db, app, User

def upgrade():
    # Add email_confirmed and email_confirmed_at columns
    with app.app_context():
        with db.engine.connect() as connection:
            connection.execute(db.text('ALTER TABLE user ADD COLUMN email_confirmed BOOLEAN DEFAULT FALSE'))
            connection.execute(db.text('ALTER TABLE user ADD COLUMN email_confirmed_at DATETIME'))
            connection.commit()

def downgrade():
    # Remove email verification columns
    with app.app_context():
        with db.engine.connect() as connection:
            connection.execute(db.text('ALTER TABLE user DROP COLUMN email_confirmed'))
            connection.execute(db.text('ALTER TABLE user DROP COLUMN email_confirmed_at'))
            connection.commit()

def confirm_email():
    with app.app_context():
        # Update the email_confirmed field for a specific user by username
        username = 'admin'  # Replace with the actual username you want to update
        user = User.query.filter_by(username=username).first()
        
        if user:
            user.email_confirmed = True
            db.session.commit()
            print(f"User {user.username}'s email confirmed status updated to True.")
        else:
            print("User not found.")

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'downgrade':
        downgrade()
    elif sys.argv[1] == "confirm_email":
        confirm_email()
    else:
        upgrade() 