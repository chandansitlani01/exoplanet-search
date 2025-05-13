import matplotlib
matplotlib.use('Agg')  # Set the backend to non-interactive 'Agg'

from flask import Flask, render_template, request, send_file, redirect, flash
from flask_socketio import SocketIO, emit
import os
import sys
import pandas as pd
from datetime import datetime
import json
import uuid
from dotenv import load_dotenv
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, BooleanField
from wtforms.validators import DataRequired, Email, ValidationError
from pymongo import MongoClient
from bson.objectid import ObjectId

# Add parent directory to path to import the exoplanet module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exoplanet import ExoplanetSearch, FalsePositiveChecker

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'secret!')

# MongoDB Atlas configuration
MONGODB_URI = os.getenv('MONGODB_URI', os.getenv("MONGO_CONNECTION_STRING"))
client = MongoClient(MONGODB_URI)
db = client.users

# Admin configuration
ADMIN_EMAIL = os.getenv('ADMIN_EMAIL', 'exoplanetsearch12@gmail.com')

login_manager = LoginManager(app)
login_manager.login_view = 'login'

socketio = SocketIO(app, 
                   cors_allowed_origins="*", 
                   async_mode='eventlet',
                   ping_timeout=240,
                   ping_interval=240,
                   max_http_buffer_size=1e8,
                   logger=True,
                   engineio_logger=True)    

# User model
class User(UserMixin):
    def __init__(self, user_data):
        self.user_data = user_data
        
    def get_id(self):
        return str(self.user_data['_id'])
        
    @property
    def is_admin(self):
        return self.user_data.get('is_admin', False)
        
    @property
    def username(self):
        return self.user_data.get('username')
        
    @property
    def email(self):
        return self.user_data.get('email')
        
    @property
    def status(self):
        return self.user_data.get('status', 'pending')

    @property
    def free_requests(self):
        return self.user_data.get('free_requests', 0)
        
    @staticmethod
    def create(username, email, password):
        user_data = {
            'username': username,
            'email': email,
            'password_hash': generate_password_hash(password),
            'is_admin': False,
            'status': 'pending',
            'free_requests': 2,  # Default number of free requests
            'created_at': datetime.utcnow()
        }
        result = db.users.insert_one(user_data)
        user_data['_id'] = result.inserted_id
        return User(user_data)

    @staticmethod
    def get_by_username(username):
        user_data = db.users.find_one({'username': username})
        return User(user_data) if user_data else None

    @staticmethod
    def get_by_id(user_id):
        try:
            user_data = db.users.find_one({'_id': ObjectId(user_id)})
            return User(user_data) if user_data else None
        except:
            return None

    def check_password(self, password):
        return check_password_hash(self.user_data['password_hash'], password)

# Registration form class
class RegistrationForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired()])
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired()])

    def validate_username(self, username):
        user = db.users.find_one({'username': username.data})
        if user:
            raise ValidationError('Username already taken')

    def validate_email(self, email):
        user = db.users.find_one({'email': email.data})
        if user:
            raise ValidationError('Email already registered')

# Login form class
class LoginForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired()])
    password = PasswordField('Password', validators=[DataRequired()])
    remember = BooleanField('Remember Me')

def emit_progress(message, status='info'):
    print(f"Emitting progress: {message} ({status})")  # Debug print
    try:
        socketio.emit('progress_update', {
            'message': message,
            'status': status
        }, namespace='/')
    except Exception as e:
        print(f"Error emitting progress: {str(e)}")

@socketio.on('connect', namespace='/')
def handle_connect():
    print('Client connected')
    emit('connection_status', {'status': 'connected'})

@socketio.on('disconnect', namespace='/')
def handle_disconnect():
    print('Client disconnected')

@socketio.on('reconnect', namespace='/')
def handle_reconnect():
    print('Client reconnected')
    emit('connection_status', {'status': 'reconnected'})

def run_exoplanet_search(planet_id, author, sector, r_star, candidates, tests_to_run):
    try:
        emit_progress('Initializing search...', 'info')
        socketio.sleep(0.1)  # Small delay to ensure message is sent
        
        exoplanet_search = ExoplanetSearch(planet_id, author, sector, candidates)
        exoplanet_search.r_star = r_star  # Set the r_star value
        
        emit_progress('Downloading data...', 'info')
        socketio.sleep(0.1)
        search_result = exoplanet_search.download_data()
        if len(search_result) == 0:
            emit_progress(f"No Data Found for {planet_id} please try another ID / sector or contact {ADMIN_EMAIL} for support", "error")
            return None, f"No Data Found for {planet_id} please try another ID / sector or contact {ADMIN_EMAIL} for support", None
        
        emit_progress('Processing data...', 'info')
        socketio.sleep(0.1)
        exoplanet_search.process_data()
        
        emit_progress('Classifying and summarizing results...', 'info')
        socketio.sleep(0.1)
        results = exoplanet_search.classify_and_summarize()
        if len(results) == 0:
            emit_progress(f"No Candidates found in {planet_id} please try different ID / sector or contact {ADMIN_EMAIL} for support")
            return None, f"No Candidates found in {planet_id} please try different ID / sector or contact {ADMIN_EMAIL} for support", None
        
        # Count initial candidates and high-scoring candidates
        num_initial = len(results)
        high_scoring = [r for r in results if r.get('score', 0) > 0.7]
        num_high_scoring = len(high_scoring)
        emit_progress(f'Checked {num_initial} initial candidates (found {num_high_scoring} with periodic transit events). Checking for false positives...', 'info')
        socketio.sleep(0.1)
        
        fp_checker = FalsePositiveChecker(results)
        data = fp_checker.plot_fp_data()
        results = fp_checker.perform_tests(data, tests_to_run)

        results = [r for r in results if r["score"] != -1]
        
        emit_progress('Saving results...', 'info')
        socketio.sleep(0.1)
        # Save results
        with open(exoplanet_search.data_dir + "/results.json", "w") as f:
            json.dump(results, f, indent=4)
        
        emit_progress('Processing and filtering data...', 'info')
        socketio.sleep(0.1)
        # Process and filter data
        print(f"Total results before filtering: {len(results)}")  # Debug log
        #filtered_data = [d for d in results if not d["is_fp"]]
        df = pd.read_json(json.dumps(results))  # Use all results instead of filtered_data
        if len(df) == 0:
            emit_progress(f"No Candidates found in {planet_id} please try different ID / sector or contact {ADMIN_EMAIL} for support")
            return None, f"No Candidates found in {planet_id} please try different ID / sector or contact {ADMIN_EMAIL} for support", None
        df = df.sort_values("period")
        df["duplicate"] = 0
        
        for i in range(len(df) - 1):
            if df.iloc[i + 1]["period"] - df.iloc[i]["period"] <= 0.01:
                if df.iloc[i]["score"] >= df.iloc[i+1]["score"]:
                    df.at[i+1, "duplicate"] = 1
                else:
                    df.at[i, "duplicate"] = 1
        
        emit_progress('Saving final data...', 'info')
        socketio.sleep(0.1)
        # Save final data
        output_path = exoplanet_search.data_dir + "/final_data.csv"
        df.to_csv(output_path)
        
        # Count non-duplicate candidates and high-scoring ones
        final_candidates = df[df["duplicate"] == 0]
        num_candidates = len(final_candidates)
        num_high_scoring_final = len(final_candidates[final_candidates["score"] > 0.7])
        emit_progress(f'Search completed successfully! Found {num_candidates} exoplanet candidates ({num_high_scoring_final} with score > 0.7).', 'success')

        # Prepare candidate details for display
        candidate_details = []
        for _, row in df.iterrows():  # Changed from final_candidates to df to include all candidates
            try:
                candidate = row.to_dict()
                candidate_dir = candidate.get('candidate_dir', '')
                if candidate_dir:
                    # Get test results from final_data.csv
                    test_results = {}
                    for test in ['bg_flux', 'pixel_level_lc', 'odd_even_transit', 'centroid_motion', 'in_out_transit']:
                        passed_key = f"{test}_test_passed"
                        if passed_key in candidate:
                            # Get the correct plot path based on test type
                            plot_path = None
                            if test == 'bg_flux':
                                plot_path = os.path.join(candidate_dir, "fp_plots", "background_flux.png")
                            elif test == 'pixel_level_lc':
                                plot_path = os.path.join(candidate_dir, "fp_plots", "pixel_level_lc.png")
                            elif test == 'in_out_transit':
                                plot_path = os.path.join(candidate_dir, "fp_plots", "in_out_transit_plot.png")
                            elif test == 'centroid_motion':
                                plot_path = os.path.join(candidate_dir, "fp_plots", "centroids_plot.png")
                            elif test == 'odd_even_transit':
                                plot_path = os.path.join(candidate_dir, "fp_plots", "odd_even_transit_plot.png")
                            
                            # Get explanation from the corresponding explanation field
                            explanation = candidate.get(f"{test}_explanation", "")
                            
                            # Convert absolute path to relative path for web access
                            if plot_path and os.path.exists(plot_path):
                                # Get the relative path from the workspace root
                                rel_path = os.path.relpath(plot_path, start=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                                print(f"Plot path for {test}: {rel_path}")  # Debug log
                                plot_path = rel_path
                            else:
                                print(f"No plot found for {test} at {plot_path}")  # Debug log
                                plot_path = None
                            
                            test_results[test] = {
                                'passed': bool(candidate.get(passed_key, 0)),
                                'plot': plot_path,
                                'explanation': explanation
                            }
                    candidate['test_results'] = test_results
                candidate_details.append(candidate)
            except Exception as e:
                print(f"Error processing candidate: {str(e)}")  # Debug log
                continue

        return output_path, None, candidate_details
    except Exception as e:
        error_msg = f'Error: {str(e)}'
        emit_progress(error_msg, 'error')
        return None, str(e), None

@app.route('/', methods=['GET', 'POST'])
@login_required
def index():
    if request.method == 'POST':
        # Check if user has free requests available
        if not current_user.is_admin:
            user = db.users.find_one({'_id': ObjectId(current_user.get_id())})
            if user.get('free_requests', 0) <= 0:
                flash(f'You have no free requests remaining. Please contact admin at {ADMIN_EMAIL} for more.', 'error')
                return render_template('index.html', error='No free requests remaining')

        # Get form data
        planet_id = request.form.get('planet_id')
        sector = request.form.get('sector')
        if sector == "":
            sector = None
        r_star = float(request.form.get('r_star', 1.0))
        author = request.form.get('author')
        candidates = int(request.form.get('candidates'))
        show_false_positives = request.form.get('show_false_positives') == 'on'
        show_duplicates = request.form.get('show_duplicates') == 'on'
        
        # Get test options
        tests_to_run = {
            "bg_flux": bool(request.form.get('bg_flux')),
            "pixel_level_lc": bool(request.form.get('pixel_level_lc')),
            "odd_even_transit": bool(request.form.get('odd_even_transit')),
            "centroid_motion": bool(request.form.get('centroid_motion')),
            "in_out_transit": bool(request.form.get('in_out_transit'))
        }

        output_path, error, candidate_details = run_exoplanet_search(planet_id, author, sector, r_star, candidates, tests_to_run)
        
        if error:
            # Return the error template with all form values preserved
            return render_template('index.html', 
                                error=error,
                                planet_id=planet_id,
                                sector=sector,
                                r_star=r_star,
                                author=author,
                                candidates=candidates,
                                show_false_positives=show_false_positives,
                                show_duplicates=show_duplicates)

        # Decrement free requests if not admin
        if not current_user.is_admin:
            db.users.update_one(
                {'_id': ObjectId(current_user.get_id())},
                {'$inc': {'free_requests': -1}}
            )
        
        # Read the CSV file for display
        result_df = pd.read_csv(output_path)
        
        # Filter out false positives if requested
        if not show_false_positives:
            print("Filtering False Positives", request.form.get("show_false_positives"))
            result_df = result_df[~result_df['is_fp']]
            if candidate_details:
                candidate_details = [c for c in candidate_details if not c.get('is_fp')]
        
        # Filter out duplicates if requested
        if not show_duplicates:
            print("Filtering Duplicates", request.form.get("show_duplicates"))
            result_df = result_df[result_df['duplicate'] == 0]
            if candidate_details:
                candidate_details = [c for c in candidate_details if not c.get('duplicate')]
        
        # Remove unnecessary columns
        columns_to_drop = ['data_dir', 'mission_dir', 'candidate_dir', 'Unnamed: 0', 'candidate']
        result_df = result_df.drop(columns=[col for col in columns_to_drop if col in result_df.columns])
        
        # Format the table HTML
        table_html = result_df.to_html(
            classes='striped responsive-table',
            index=False,
            border=0,
            justify='left'
        )
        
        return render_template('index.html', 
                            table=table_html,
                            planet_id=planet_id,
                            output_path=output_path,
                            candidate_details=candidate_details,
                            show_false_positives=show_false_positives,
                            show_duplicates=show_duplicates)
    
    return render_template('index.html')

@app.route('/download/<path:filepath>')
def download_file(filepath):
    try:
        return send_file(filepath, 
                        mimetype='text/csv',
                        as_attachment=True,
                        download_name='exoplanet_results.csv')
    except Exception as e:
        return str(e), 404

@app.route('/plot/<path:filepath>')
def serve_plot(filepath):
    try:
        print(f"Attempting to serve plot: {filepath}")  # Debug log
        # Convert relative path to absolute path
        abs_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), filepath)
        print(f"Absolute path: {abs_path}")  # Debug log
        if not os.path.exists(abs_path):
            print(f"File not found: {abs_path}")  # Debug log
            return "Plot not found", 404
        return send_file(abs_path, mimetype='image/png')
    except Exception as e:
        print(f"Error serving plot: {str(e)}")  # Debug log
        return str(e), 404

# Add admin routes
@app.route('/admin')
@login_required
def admin_dashboard():
    if not current_user.is_admin:
        return "Unauthorized", 403
    
    pending_users = list(db.users.find({'status': 'pending'}))
    all_users = list(db.users.find({'is_admin': False}))  # Get all non-admin users
    return render_template('admin.html', pending_users=pending_users, all_users=all_users)

@app.route('/admin/approve/<string:user_id>')
@login_required
def approve_user(user_id):
    if not current_user.is_admin:
        return "Unauthorized", 403
    
    db.users.update_one({'_id': ObjectId(user_id)}, {'$set': {'status': 'approved'}})
    return redirect('/admin')

@app.route('/admin/reject/<string:user_id>')
@login_required
def reject_user(user_id):
    if not current_user.is_admin:
        return "Unauthorized", 403
    
    db.users.update_one({'_id': ObjectId(user_id)}, {'$set': {'status': 'rejected'}})
    return redirect('/admin')

@app.route('/admin/add_requests/<string:user_id>', methods=['POST'])
@login_required
def add_requests(user_id):
    if not current_user.is_admin:
        return "Unauthorized", 403
    
    try:
        requests_to_add = int(request.form.get('requests', 0))
        if requests_to_add > 0:
            db.users.update_one(
                {'_id': ObjectId(user_id)},
                {'$inc': {'free_requests': requests_to_add}}
            )
            flash(f'Successfully added {requests_to_add} requests to user.', 'success')
    except ValueError:
        flash('Invalid number of requests.', 'error')
    
    return redirect('/admin')

# Add auth routes
@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect('/')
    
    form = RegistrationForm()
    if form.validate_on_submit():
        user = User.create(form.username.data, form.email.data, form.password.data)
        flash(f'Registration successful! Your account is pending admin approval. For faster approval, please contact {ADMIN_EMAIL}', 'info')
        return redirect('/login')
    
    return render_template('register.html', form=form)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect('/')
    
    form = LoginForm()
    if form.validate_on_submit():
        user = User.get_by_username(form.username.data)
        if user and user.check_password(form.password.data):
            if user.status == 'approved':
                login_user(user, remember=form.remember.data)
                return redirect('/')
            elif user.status == 'pending':
                return "Your account is pending admin approval"
            else:
                return "Your account has been rejected"
        return "Invalid username or password"
    
    return render_template('login.html', form=form)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect('/')

# Add user loader
@login_manager.user_loader
def load_user(user_id):
    return User.get_by_id(user_id)

@app.route('/get_request_count')
@login_required
def get_request_count():
    if current_user.is_admin:
        return {'free_requests': 'unlimited'}
    user = db.users.find_one({'_id': ObjectId(current_user.get_id())})
    return {'free_requests': user.get('free_requests', 0)}

if __name__ == '__main__':
    socketio.run(app, debug=os.getenv("DEBUG", True), host='0.0.0.0', port=os.getenv("PORT",5001))
