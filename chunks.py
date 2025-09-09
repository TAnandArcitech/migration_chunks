import sys
import bson
import pymongo
from bson.son import SON
import psycopg2
from psycopg2.extras import RealDictCursor, execute_batch
import uuid
import json
from datetime import datetime, timezone, timedelta
from pprint import pprint
import time
import numpy as np
from contextlib import contextmanager

print("Python executable:", sys.executable)
print("Python version:", sys.version)
print("BSON module location:", bson.__file__)
print("PyMongo version:", pymongo.__version__)
print("SON test:", SON([("a", 1), ("b", 2)]))

# Configuration - Using the same as your original script
MONGO_URI = ""
MONGO_DB = "" 
MONGO_COLLECTION = ""

PG_HOST = ""
PG_PORT = ""
PG_DATABASE = ""
PG_USER = ""
PG_PASSWORD = ""
# Migration settings - Enhanced for better resumability
BATCH_SIZE = 100
RESUME_MODE = True  # Set to True by default for resume capability
SKIP_DUPLICATES = True
MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds
CONNECTION_TIMEOUT = 30  # seconds

# Progress tracking settings
PROGRESS_LOG_INTERVAL = 10  # Log progress every 10 batches

# Connection parameters with better timeout handling
PG_CONNECTION_PARAMS = {
    'host': PG_HOST,
    'port': PG_PORT,
    'database': PG_DATABASE,
    'user': PG_USER,
    'password': PG_PASSWORD,
    'connect_timeout': CONNECTION_TIMEOUT,
    'keepalives_idle': 600,
    'keepalives_interval': 30,
    'keepalives_count': 3,
    'application_name': 'email_migration'
}

class DatabaseManager:
    def __init__(self):
        self.mongo_client = None
        self.pg_conn = None
        self.db = None
        self.collection = None
        
    def connect_mongodb(self):
        """Connect to MongoDB with retry logic"""
        for attempt in range(MAX_RETRIES):
            try:
                if self.mongo_client:
                    self.mongo_client.close()
                    
                self.mongo_client = pymongo.MongoClient(MONGO_URI)
                self.db = self.mongo_client[MONGO_DB]
                self.collection = self.db[MONGO_COLLECTION]
                self.mongo_client.admin.command('ping')
                print(f"Successfully connected to MongoDB (attempt {attempt + 1})")
                return True
            except Exception as e:
                print(f"MongoDB connection attempt {attempt + 1} failed: {e}")
                if attempt == MAX_RETRIES - 1:
                    return False
                time.sleep(RETRY_DELAY)
        return False
    
    def connect_postgresql(self):
        """Connect to PostgreSQL with retry logic"""
        for attempt in range(MAX_RETRIES):
            try:
                if self.pg_conn:
                    try:
                        self.pg_conn.close()
                    except:
                        pass
                        
                self.pg_conn = psycopg2.connect(**PG_CONNECTION_PARAMS)
                self.pg_conn.autocommit = False
                
                # Test connection
                with self.pg_conn.cursor() as cursor:
                    cursor.execute("SELECT 1;")
                    cursor.fetchone()
                    
                print(f"Successfully connected to PostgreSQL (attempt {attempt + 1})")
                return True
            except Exception as e:
                print(f"PostgreSQL connection attempt {attempt + 1} failed: {e}")
                if attempt == MAX_RETRIES - 1:
                    return False
                time.sleep(RETRY_DELAY)
        return False
    
    def is_postgres_connected(self):
        """Check if PostgreSQL connection is alive"""
        if not self.pg_conn:
            return False
        try:
            with self.pg_conn.cursor() as cursor:
                cursor.execute("SELECT 1;")
                cursor.fetchone()
            return True
        except Exception:
            return False
    
    def ensure_postgres_connection(self):
        """Ensure PostgreSQL connection is alive, reconnect if needed"""
        if not self.is_postgres_connected():
            print("PostgreSQL connection lost, reconnecting...")
            return self.connect_postgresql()
        return True
    
    def execute_with_retry(self, operation, *args, **kwargs):
        """Execute database operation with retry on connection failure"""
        for attempt in range(MAX_RETRIES):
            try:
                if not self.ensure_postgres_connection():
                    raise Exception("Could not establish PostgreSQL connection")
                
                return operation(*args, **kwargs)
                
            except (psycopg2.OperationalError, psycopg2.InterfaceError) as e:
                print(f"Database operation failed (attempt {attempt + 1}): {e}")
                if attempt == MAX_RETRIES - 1:
                    raise
                time.sleep(RETRY_DELAY)
            except Exception as e:
                # For other exceptions, don't retry
                raise e
    
    def close_connections(self):
        """Safely close all connections"""
        if self.pg_conn:
            try:
                self.pg_conn.close()
            except:
                pass
        if self.mongo_client:
            try:
                self.mongo_client.close()
            except:
                pass

# Initialize database manager
db_manager = DatabaseManager()

# Connect to databases
if not db_manager.connect_mongodb():
    print("Failed to connect to MongoDB after retries")
    sys.exit(1)

if not db_manager.connect_postgresql():
    print("Failed to connect to PostgreSQL after retries") 
    sys.exit(1)

# Enable pgvector extension
def enable_pgvector():
    with db_manager.pg_conn.cursor() as cursor:
        cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    db_manager.pg_conn.commit()
    print("pgvector extension enabled")

db_manager.execute_with_retry(enable_pgvector)

# Determine vector dimensions from a sample document
print("Determining vector dimensions from documents...")
sample_doc = db_manager.collection.find_one({"embedding": {"$exists": True}})
if sample_doc and 'embedding' in sample_doc:
    vector_dim = len(sample_doc['embedding'])
    print(f"Vector dimension: {vector_dim}")
else:
    print("No embedding found in any document, defaulting to 1536 dimensions")
    vector_dim = 1536

# Table creation without migration progress tracking
CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS email_chunks (
    id TEXT PRIMARY KEY,
    text TEXT,
    embedding vector({vector_dim}),
    email_id TEXT,
    user_id TEXT,
    sender TEXT,
    sender_name TEXT,
    to_names TEXT[],
    to_addresses TEXT[],
    cc_names TEXT[],
    cc_addresses TEXT[],
    subject TEXT,
    source TEXT,
    email TEXT,
    email_link TEXT,
    is_read BOOLEAN,
    is_sent BOOLEAN,
    starred BOOLEAN,
    hasAttachments BOOLEAN,
    email_content TEXT,
    email_created_date_time TIMESTAMPTZ
);
"""

def create_tables():
    with db_manager.pg_conn.cursor() as cursor:
        cursor.execute(CREATE_TABLE_SQL)
    db_manager.pg_conn.commit()
    print("Tables created/verified successfully")

db_manager.execute_with_retry(create_tables)

# Resume capability functions - modified to work with all data
def get_existing_record_count():
    """Get count of all existing records in PostgreSQL table"""
    try:
        with db_manager.pg_conn.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) FROM email_chunks")
            result = cursor.fetchone()
            return result[0] if result else 0
    except Exception as e:
        print(f"Error getting existing record count: {e}")
        return 0

def get_last_inserted_id():
    """Get the last inserted record ID to determine resume point"""
    try:
        with db_manager.pg_conn.cursor() as cursor:
            cursor.execute("""
                SELECT id FROM email_chunks
                ORDER BY email_created_date_time DESC, id DESC
                LIMIT 1
            """)
            result = cursor.fetchone()
            return result[0] if result else None
    except Exception as e:
        print(f"Error getting last inserted ID: {e}")
        return None

# Keep your existing transformation functions
def convert_object_id_to_text(obj_id_str):
    if not obj_id_str:
        return None
    return str(obj_id_str)

def convert_date_field_exact(date_obj):
    """Convert MongoDB date to Python datetime for TIMESTAMPTZ"""
    if not date_obj:
        return None
    
    if isinstance(date_obj, datetime):
        if date_obj.tzinfo is None:
            from datetime import timezone
            return date_obj.replace(tzinfo=timezone.utc)
        return date_obj
    
    if isinstance(date_obj, dict) and '$date' in date_obj:
        try:
            return datetime.fromisoformat(date_obj['$date'].replace('Z', '+00:00'))
        except Exception:
            return None
    
    if isinstance(date_obj, str):
        try:
            return datetime.fromisoformat(date_obj.replace('Z', '+00:00'))
        except Exception:
            return None
    
    return None

def convert_embedding_to_vector(embedding):
    if not embedding or not isinstance(embedding, list):
        return None
    try:
        np_array = np.array(embedding, dtype=np.float32)
        vector_str = '[' + ','.join(map(str, np_array.tolist())) + ']'
        return vector_str
    except Exception as e:
        print(f"Error converting embedding: {e}")
        return None

def transform_email_document(mongo_doc):
    try:
        transformed_doc = {}
        if '_id' in mongo_doc:
            transformed_doc['id'] = convert_object_id_to_text(str(mongo_doc['_id']))
        
        if 'user' in mongo_doc:
            transformed_doc['user_id'] = convert_object_id_to_text(str(mongo_doc['user']))
        elif 'user_id' in mongo_doc:
            transformed_doc['user_id'] = convert_object_id_to_text(str(mongo_doc['user_id']))
        
        if 'email_id' in mongo_doc:
            transformed_doc['email_id'] = convert_object_id_to_text(str(mongo_doc['email_id']))
        
        if 'text' in mongo_doc:
            transformed_doc['text'] = mongo_doc['text']
        
        if 'embedding' in mongo_doc:
            transformed_doc['embedding'] = convert_embedding_to_vector(mongo_doc['embedding'])
        
        email_fields = ['sender', 'sender_name', 'subject', 'source', 'email', 'email_link', 'email_content']
        for field in email_fields:
            if field in mongo_doc:
                transformed_doc[field] = mongo_doc[field]
        
        array_fields = ['to_names', 'to_addresses', 'cc_names', 'cc_addresses']
        for field in array_fields:
            if field in mongo_doc and mongo_doc[field]:
                transformed_doc[field] = mongo_doc[field]
            else:
                transformed_doc[field] = []
        
        boolean_fields = ['is_read', 'is_sent', 'starred']
        for field in boolean_fields:
            if field in mongo_doc:
                transformed_doc[field] = bool(mongo_doc[field])
        
        if 'hasAttachments' in mongo_doc:
            transformed_doc['hasAttachments'] = bool(mongo_doc['hasAttachments'])
        
        if 'email_created_date_time' in mongo_doc:
            transformed_doc['email_created_date_time'] = convert_date_field_exact(mongo_doc['email_created_date_time'])

        return transformed_doc
    
    except Exception as e:
        print(f"Error transforming document {mongo_doc.get('_id', 'unknown')}: {e}")
        print(f"Document data keys: {list(mongo_doc.keys()) if mongo_doc else 'None'}")
        return None

# Migration setup with improved resume capability for all data
print("🔍 Counting all documents...")

# Count all documents efficiently using collection stats
total_docs = db_manager.collection.estimated_document_count()

print(f"📊 Total documents in MongoDB: {total_docs:,}")

if total_docs == 0:
    print("No documents found in collection!")
    sys.exit(0)

# Check existing records to determine resume point
existing_count = db_manager.execute_with_retry(get_existing_record_count)
skip_offset = 0

if existing_count > 0 and RESUME_MODE:
    skip_offset = existing_count
    print(f"Found {existing_count:,} existing records in PostgreSQL")
    print(f"Resuming migration from record #{existing_count + 1}")
    print(f"Remaining to migrate: {total_docs - existing_count:,} documents")
    
    if existing_count >= total_docs:
        print("✅ Migration appears to be complete - all records already exist!")
        remaining = total_docs - existing_count
        if remaining <= 0:
            print("🏁 No additional records to migrate. Exiting.")
            sys.exit(0)

# Insert statement with conflict handling
insert_sql = """
INSERT INTO email_chunks (
    id, text, embedding, email_id, user_id, sender, sender_name,
    to_names, to_addresses, cc_names, cc_addresses, subject, source,
    email, email_link, is_read, is_sent, starred, hasAttachments,
    email_content, email_created_date_time
) VALUES (
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
)
"""
if SKIP_DUPLICATES:
    insert_sql += " ON CONFLICT (id) DO NOTHING"

def execute_batch_insert(batch_values, batch_num, processed_so_far):
    """Execute batch insert with connection retry and detailed logging"""
    def _do_insert():
        with db_manager.pg_conn.cursor() as pg_cursor:
            execute_batch(pg_cursor, insert_sql, batch_values, page_size=len(batch_values))
        db_manager.pg_conn.commit()  # Explicit commit after each batch
        print(f"✓ Batch #{batch_num} committed: {len(batch_values)} records saved to database")
        print(f"   Total progress: {processed_so_far:,}/{total_docs:,} ({(processed_so_far/total_docs)*100:.1f}%)")
    
    db_manager.execute_with_retry(_do_insert)

# Enhanced migration with pagination-based resume for all data
print("Starting enhanced migration process for ALL data...")
start_time = time.time()
processed = skip_offset  # Start from where we left off
successful = skip_offset  # Assume existing records were successful
errors = 0
batch_values = []
batch_number = 0

try:
    # Use skip() and limit() for proper pagination
    print(f"📄 Starting MongoDB cursor, skip={skip_offset}, batch_size={BATCH_SIZE}")
    
    # Process in chunks to avoid memory issues with large datasets
    remaining_docs = total_docs - skip_offset
    processed_in_session = 0
    
    while processed_in_session < remaining_docs:
        current_skip = skip_offset + processed_in_session
        current_limit = min(BATCH_SIZE, remaining_docs - processed_in_session)
        
        print(f"🔄 Processing batch: skip={current_skip}, limit={current_limit}")
        
        # Get current batch from MongoDB
        batch_cursor = db_manager.collection.find().skip(current_skip).limit(current_limit)
        
        batch_docs = []
        for mongo_doc in batch_cursor:
            batch_docs.append(mongo_doc)
        
        if not batch_docs:
            print("📭 No more documents to process")
            break
            
        # Transform and prepare batch
        for mongo_doc in batch_docs:
            try:
                transformed_doc = transform_email_document(mongo_doc)
                
                if transformed_doc is None:
                    errors += 1
                    processed += 1
                    continue
                
                values = (
                    transformed_doc.get('id'),
                    transformed_doc.get('text'),
                    transformed_doc.get('embedding'),
                    transformed_doc.get('email_id'),
                    transformed_doc.get('user_id'),
                    transformed_doc.get('sender'),
                    transformed_doc.get('sender_name'),
                    transformed_doc.get('to_names', []),
                    transformed_doc.get('to_addresses', []),
                    transformed_doc.get('cc_names', []),
                    transformed_doc.get('cc_addresses', []),
                    transformed_doc.get('subject'),
                    transformed_doc.get('source'),
                    transformed_doc.get('email'),
                    transformed_doc.get('email_link'),
                    transformed_doc.get('is_read'),
                    transformed_doc.get('is_sent'),
                    transformed_doc.get('starred'),
                    transformed_doc.get('hasAttachments'),
                    transformed_doc.get('email_content'),
                    transformed_doc.get('email_created_date_time')
                )
                
                batch_values.append(values)
                processed += 1
                processed_in_session += 1
                
            except Exception as e:
                print(f"Error processing document {mongo_doc.get('_id', 'unknown')}: {e}")
                errors += 1
                processed += 1
                processed_in_session += 1
        
        # Insert current batch
        if batch_values:
            batch_number += 1
            try:
                execute_batch_insert(batch_values, batch_number, processed)
                successful += len(batch_values)
                
                # Log progress every N batches
                if batch_number % PROGRESS_LOG_INTERVAL == 0:
                    elapsed = time.time() - start_time
                    rate = processed_in_session / elapsed if elapsed > 0 else 0
                    print(f"📊 Session Progress: {processed_in_session:,} docs processed - "
                          f"{successful - skip_offset:,} successful, {errors:,} errors - "
                          f"{rate:.1f} docs/sec")
                        
            except Exception as e:
                print(f"❌ Batch #{batch_number} insert failed: {e}")
                errors += len(batch_values)
            
            batch_values = []
        
        batch_cursor.close()

except KeyboardInterrupt:
    print(f"\n⚠️  Migration interrupted by user at batch #{batch_number}")
    print(f"Progress: {processed:,} total processed ({processed_in_session:,} in this session)")
    print("💡 To resume, simply run the script again - it will automatically start from where it left off")
except Exception as e:
    print(f"❌ Unexpected error during migration: {e}")
    import traceback
    traceback.print_exc()

# Migration summary
end_time = time.time()
duration = end_time - start_time

print("\n" + "="*80)
print(f"EMAIL CHUNKS MIGRATION SUMMARY (FULL DATA)")
print("="*80)
print(f"Total batches processed in session: {batch_number}")
print(f"Documents processed in session: {processed_in_session:,}")
print(f"Total documents processed: {processed:,}")
print(f"Successfully migrated in session: {successful - skip_offset:,}")
print(f"Total documents migrated: {successful:,}")
print(f"Errors in session: {errors:,}")
print(f"Duration: {duration:.2f} seconds")
if duration > 0:
    print(f"Average speed: {processed_in_session/duration:.1f} docs/second")
print(f"Batch size: {BATCH_SIZE}")

if successful > 0:
    print(f"✅ Migration session completed!")
    print(f"💾 {successful:,} records now in database")

# Final verification
final_count = db_manager.execute_with_retry(get_existing_record_count)
print(f"🔍 Final verification: {final_count:,} records in PostgreSQL table")

if final_count >= total_docs:
    print(f"🎉 MIGRATION COMPLETE! All {total_docs:,} documents have been migrated successfully!")
else:
    remaining = total_docs - final_count
    print(f"📋 {remaining:,} documents remaining to migrate in future runs")

# Close connections
db_manager.close_connections()
print(f"\n🏁 Migration process finished!")