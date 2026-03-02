import imaplib # The built-in library for the IMAP email protocol
import email   # The built-in library to decode messy MIME email data
from email.header import decode_header

# ==========================================
# 1. YOUR SECURE CREDENTIALS
# ==========================================
# NEVER put your real password here. Use a Google App Password!
EMAIL_ACCOUNT = "your_email@gmail.com"
APP_PASSWORD = "your_16_letter_app_password_here" 

# ==========================================
# 2. HELPER FUNCTION: CLEANING MESSY TEXT
# ==========================================
def clean_subject(raw_subject):
    """
    Email subjects are often encoded in weird formats like '=?utf-8?q?Hello?='.
    This function translates that garbage back into normal English.
    """
    decoded_bytes, charset = decode_header(raw_subject)[0]
    if isinstance(decoded_bytes, bytes):
        # If it's bytes, decode it to a string using its character set (usually utf-8)
        charset = charset or "utf-8"
        return decoded_bytes.decode(charset)
    return decoded_bytes

def extract_body(email_message):
    """
    Emails contain HTML, CSS, and attachments. 
    This function digs through the email to find the pure, plain text version.
    """
    # If the email is a simple text email (not multipart)
    if not email_message.is_multipart():
        return email_message.get_payload(decode=True).decode()

    # If the email has multiple parts (HTML, Text, Images), we "walk" through them
    for part in email_message.walk():
        # We ONLY want the plain text part. We ignore HTML and attachments to save AI tokens!
        if part.get_content_type() == "text/plain":
            return part.get_payload(decode=True).decode()
            
    return "No plain text body found."

# ==========================================
# 3. MAIN SCRIPT: FETCHING THE EMAILS
# ==========================================
def fetch_latest_emails(num_emails=3):
    print("🌐 Connecting to Gmail servers...")
    
    try:
        # 1. Connect to Gmail's secure IMAP server
        mail = imaplib.IMAP4_SSL("imap.gmail.com")
        
        # 2. Log in using your credentials
        mail.login(EMAIL_ACCOUNT, APP_PASSWORD)
        print("✅ Login successful!\n")
        
        # 3. Select the Inbox (you could also select "Sent" or "Trash")
        mail.select("inbox")
        
        # 4. Search for ALL emails (returns a status and a list of email IDs)
        status, messages = mail.search(None, "ALL")
        
        # Convert the massive string of IDs into a Python list: ['1', '2', '3'...]
        email_ids = messages[0].split()
        
        # Grab the last N emails (the newest ones!)
        latest_ids = email_ids[-num_emails:]
        
        processed_emails = []

        # 5. Loop through the newest IDs and download them
        for e_id in latest_ids:
            print(f"📥 Downloading email ID: {e_id.decode()}...")
            
            # Fetch the raw email data (RFC822 is the standard email format code)
            status, raw_data = mail.fetch(e_id, "(RFC822)")
            
            # The data comes in a weird tuple, we just want the bytes
            raw_email_bytes = raw_data[0][1]
            
            # Convert the raw bytes into a Python Email Object
            email_message = email.message_from_bytes(raw_email_bytes)
            
            # 6. Extract the clean data
            sender = email_message.get("From")
            date = email_message.get("Date")
            subject = clean_subject(email_message.get("Subject"))
            body = extract_body(email_message)
            
            # Package it nicely into a dictionary (Just like Phase 1!)
            clean_email = {
                "sender": sender,
                "date": date,
                "subject": subject,
                "body": body[:500] # We cut off the body at 500 characters so it doesn't flood your screen
            }
            
            processed_emails.append(clean_email)
            
        # Logout and close the connection
        mail.logout()
        return processed_emails

    except Exception as e:
        print(f"❌ Error connecting to email: {e}")
        return []

# ==========================================
# 4. RUN THE TEST
# ==========================================
if __name__ == "__main__":
    # Fetch the 3 newest emails
    my_inbox = fetch_latest_emails(3)
    
    print("\n" + "="*50)
    print("📬 YOUR REAL INBOX")
    print("="*50)
    
    for mail in my_inbox:
        print(f"From:    {mail['sender']}")
        print(f"Date:    {mail['date']}")
        print(f"Subject: {mail['subject']}")
        print(f"Body:    {mail['body']}...\n")
        print("-" * 50)
        
    print("\n💡 NEXT STEP: Pass these dictionaries into our Engine 1 (AI Summarizer) from Phase 1!")