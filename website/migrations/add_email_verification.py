from flask import Flask
from flask_sqlalchemy import SQLAlchemy
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from website.app import db, app

def upgrade():
    # Add email_confirmed and email_confirmed_at columns
    with app.app_context():
        with db.engine.connect() as connection:
            connection.execute(db.text('ALTER TABLE users ADD COLUMN email_confirmed BOOLEAN DEFAULT FALSE'))
            connection.execute(db.text('ALTER TABLE users ADD COLUMN email_confirmed_at DATETIME'))
            connection.commit()

def downgrade():
    # Remove email verification columns
    with app.app_context():
        with db.engine.connect() as connection:
            connection.execute(db.text('ALTER TABLE users DROP COLUMN email_confirmed'))
            connection.execute(db.text('ALTER TABLE users DROP COLUMN email_confirmed_at'))
            connection.commit()

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'downgrade':
        downgrade()
    else:
        upgrade() 