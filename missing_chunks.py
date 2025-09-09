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
import os

print("Starting Missing Records Migration Script")
print("Python version:", sys.version)
print("PyMongo version:", pymongo.__version__)

# Configuration - Using the same as your original script
MONGO_URI = ""
MONGO_DB = "" 
MONGO_COLLECTION = ""

PG_HOST = ""
PG_PORT = ""
PG_DATABASE = ""
PG_USER = ""
PG_PASSWORD = ""

# Migration settings
BATCH_SIZE = 100
RESUME_MODE = True
SKIP_DUPLICATES = True
MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds
CONNECTION_TIMEOUT = 30  # seconds

# Progress tracking
PROGRESS_LOG_INTERVAL = 10  # Log progress every 10 batches
MISSING_IDS_FILENAME = "missing_ids.json"  # File to store/load missing IDs for resumability

# Connection parameters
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
    'application_name': 'missing_email_migration'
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

def get_missing_ids():
    """
    Function to get IDs that exist in MongoDB but not in PostgreSQL.
    This is a separate function so it can be commented out after the first run
    and replaced with loading IDs from file for better resumability.
    """
    print(" Finding missing IDs between MongoDB and PostgreSQL...")

    # Connect to MongoDB
    mongo_client = pymongo.MongoClient(MONGO_URI)
    mongo_db = mongo_client[MONGO_DB]
    mongo_collection = mongo_db[MONGO_COLLECTION]

    # Get all MongoDB _id values
    print(" Fetching all MongoDB IDs...")
    mongo_ids = set(str(record['_id']) for record in mongo_collection.find({}, {'_id': 1}))
    print(f"Total MongoDB IDs: {len(mongo_ids):,}")

    # Connect to PostgreSQL
    postgres_conn = psycopg2.connect(**PG_CONNECTION_PARAMS)
    postgres_cursor = postgres_conn.cursor()

    # Get all PostgreSQL ids
    print(" Fetching all PostgreSQL IDs...")
    postgres_cursor.execute("SELECT id FROM email_chunks;")
    postgres_ids = set(str(record[0]) for record in postgres_cursor.fetchall())
    print(f"Total PostgreSQL IDs: {len(postgres_ids):,}")

    # Find missing IDs in PostgreSQL
    missing_ids = list(mongo_ids - postgres_ids)
    missing_count = len(missing_ids)
    print(f" Found {missing_count:,} missing IDs in PostgreSQL")

    # Close connections
    postgres_cursor.close()
    postgres_conn.close()
    mongo_client.close()

    # Save missing IDs to file for resume capability
    with open(MISSING_IDS_FILENAME, 'w') as f:
        json.dump(missing_ids, f)
    
    print(f" Saved missing IDs to {MISSING_IDS_FILENAME}")
    
    return missing_ids

def load_missing_ids_from_file():
    """Load missing IDs from file"""
    try:
        with open(MISSING_IDS_FILENAME, 'r') as f:
            missing_ids = json.load(f)
        print(f" Loaded {len(missing_ids):,} missing IDs from {MISSING_IDS_FILENAME}")
        return missing_ids
    except FileNotFoundError:
        print(f" Missing IDs file not found. Will generate new list.")
        return None
    except json.JSONDecodeError:
        print(f" Error parsing missing IDs file. Will generate new list.")
        return None

def save_progress(remaining_ids):
    """Save remaining IDs to file for resume capability"""
    with open(MISSING_IDS_FILENAME, 'w') as f:
        json.dump(remaining_ids, f)
    print(f" Saved remaining {len(remaining_ids):,} IDs to {MISSING_IDS_FILENAME}")

# Data transformation functions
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

def get_vector_dimension(db_manager):
    """Determine vector dimensions from an existing document"""
    print("Determining vector dimensions...")
    sample_doc = db_manager.collection.find_one({"embedding": {"$exists": True}})
    if sample_doc and 'embedding' in sample_doc:
        vector_dim = len(sample_doc['embedding'])
        print(f"Vector dimension: {vector_dim}")
        return vector_dim
    else:
        print("No embedding found, defaulting to 1536 dimensions")
        return 1536

def execute_batch_insert(db_manager, batch_values, batch_num, processed_so_far, total_count):
    """Execute batch insert with connection retry and detailed logging"""
    def _do_insert():
        with db_manager.pg_conn.cursor() as pg_cursor:
            execute_batch(pg_cursor, insert_sql, batch_values, page_size=len(batch_values))
        db_manager.pg_conn.commit()  # Explicit commit after each batch
        print(f"✓ Batch #{batch_num} committed: {len(batch_values)} records saved to database")
        print(f"   Total progress: {processed_so_far:,}/{total_count:,} ({(processed_so_far/total_count)*100:.1f}%)")
    
    db_manager.execute_with_retry(_do_insert)

# Main migration function for missing records
def migrate_missing_records(missing_ids):
    """Migrate only the missing records by ID"""
    # Initialize database manager
    db_manager = DatabaseManager()

    # Connect to databases
    if not db_manager.connect_mongodb():
        print("Failed to connect to MongoDB after retries")
        sys.exit(1)

    if not db_manager.connect_postgresql():
        print("Failed to connect to PostgreSQL after retries") 
        sys.exit(1)

    # Verify pgvector extension
    def verify_pgvector():
        with db_manager.pg_conn.cursor() as cursor:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        db_manager.pg_conn.commit()
        print("pgvector extension verified")

    db_manager.execute_with_retry(verify_pgvector)
    
    # Get vector dimension from existing documents
    vector_dim = get_vector_dimension(db_manager)
    
    # Verify table structure matches our expectations
    def verify_table():
        with db_manager.pg_conn.cursor() as cursor:
            cursor.execute("""
                SELECT column_name, data_type 
                FROM information_schema.columns 
                WHERE table_name = 'email_chunks';
            """)
            columns = cursor.fetchall()
            print(f"Verified table structure with {len(columns)} columns")
    
    db_manager.execute_with_retry(verify_table)
    
    # Start migration process
    total_missing = len(missing_ids)
    print(f"Starting migration of {total_missing:,} missing records...")
    
    # Insert statement - same as original script
    global insert_sql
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
    
    # Migration tracking
    start_time = time.time()
    processed = 0
    successful = 0
    errors = 0
    batch_values = []
    batch_number = 0
    
    # Create a copy of missing_ids to modify during processing
    remaining_ids = missing_ids.copy()
    
    # Process in batches
    try:
        while remaining_ids:
            # Take a batch of IDs
            batch_ids = remaining_ids[:BATCH_SIZE]
            if not batch_ids:
                break
                
            # Convert string IDs to ObjectId for MongoDB query
            object_ids = []
            for id_str in batch_ids:
                try:
                    # Try to convert to ObjectId if it's in that format
                    if len(id_str) == 24 and all(c in '0123456789abcdef' for c in id_str):
                        object_ids.append(bson.ObjectId(id_str))
                    else:
                        # Otherwise keep as string
                        object_ids.append(id_str)
                except:
                    # If conversion fails, keep as string
                    object_ids.append(id_str)
                    
            # Query MongoDB for these IDs
            query = {"_id": {"$in": object_ids}}
            batch_docs = list(db_manager.collection.find(query))
            
            print(f" Found {len(batch_docs)} documents for batch of {len(batch_ids)} IDs")
            
            # Transform and prepare batch
            for mongo_doc in batch_docs:
                try:
                    transformed_doc = transform_email_document(mongo_doc)
                    
                    if transformed_doc is None:
                        errors += 1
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
                    
                except Exception as e:
                    print(f"Error processing document {mongo_doc.get('_id', 'unknown')}: {e}")
                    errors += 1
            
            # Insert current batch
            if batch_values:
                batch_number += 1
                try:
                    execute_batch_insert(db_manager, batch_values, batch_number, processed + len(batch_values), total_missing)
                    successful += len(batch_values)
                    
                    # Log progress every N batches
                    if batch_number % PROGRESS_LOG_INTERVAL == 0:
                        elapsed = time.time() - start_time
                        rate = processed / elapsed if elapsed > 0 else 0
                        print(f" Progress: {processed:,} docs processed - "
                              f"{successful:,} successful, {errors:,} errors - "
                              f"{rate:.1f} docs/sec")
                except Exception as e:
                    print(f"❌ Batch #{batch_number} insert failed: {e}")
                    errors += len(batch_values)
            
            # Update processed count and remove processed IDs from remaining list
            processed += len(batch_ids)
            remaining_ids = remaining_ids[len(batch_ids):]
            
            # Save progress to file for resumability
            if batch_number % 10 == 0:
                save_progress(remaining_ids)
                
            # Clear batch values for next iteration
            batch_values = []
            
    except KeyboardInterrupt:
        print(f"\n Migration interrupted by user at batch #{batch_number}")
        print(f"Progress: {processed:,} of {total_missing:,} processed")
        save_progress(remaining_ids)
        print(" To resume, simply run the script again - it will automatically start from where it left off")
    except Exception as e:
        print(f" Unexpected error during migration: {e}")
        import traceback
        traceback.print_exc()
        save_progress(remaining_ids)
    
    # Migration summary
    end_time = time.time()
    duration = end_time - start_time
    
    print("\n" + "="*80)
    print(f"MISSING EMAIL CHUNKS MIGRATION SUMMARY")
    print("="*80)
    print(f"Total batches processed: {batch_number}")
    print(f"Records processed: {processed:,}")
    print(f"Successfully migrated: {successful:,}")
    print(f"Errors: {errors:,}")
    print(f"Remaining to process: {len(remaining_ids):,}")
    print(f"Duration: {duration:.2f} seconds")
    if duration > 0:
        print(f"Average speed: {processed/duration:.1f} docs/second")
    print(f"Batch size: {BATCH_SIZE}")
    
    if successful > 0:
        print(f"  Migration session completed!")
        print(f" {successful:,} missing records now in database")
    
    # Final verification if all processed
    if len(remaining_ids) == 0:
        # Connect to databases for verification
        mongo_client = pymongo.MongoClient(MONGO_URI)
        mongo_db = mongo_client[MONGO_DB]
        mongo_collection = mongo_db[MONGO_COLLECTION]
        
        postgres_conn = psycopg2.connect(**PG_CONNECTION_PARAMS)
        postgres_cursor = postgres_conn.cursor()
        
        # Count total records in MongoDB
        mongo_count = mongo_collection.count_documents({})
        
        # Count total records in PostgreSQL
        postgres_cursor.execute("SELECT COUNT(*) FROM email_chunks;")
        postgres_count = postgres_cursor.fetchone()[0]
        
        print(f"\n Final verification:")
        print(f"MongoDB total records: {mongo_count:,}")
        print(f"PostgreSQL total records: {postgres_count:,}")
        print(f"Difference: {mongo_count - postgres_count:,}")
        
        # Close verification connections
        postgres_cursor.close()
        postgres_conn.close()
        mongo_client.close()
    
    # Close connections
    db_manager.close_connections()
    print(f"\n Migration process finished!")

if __name__ == "__main__":
    # Check if we have missing IDs saved from a previous run
    missing_ids = load_missing_ids_from_file()
    
    # If no saved missing IDs found, generate new list
    if missing_ids is None:
        missing_ids = get_missing_ids()
    
    # Start migration of missing records
    if missing_ids and len(missing_ids) > 0:
        migrate_missing_records(missing_ids)
    else:
        print("No missing records to migrate!")