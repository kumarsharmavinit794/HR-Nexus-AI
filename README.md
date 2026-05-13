# HR Chatbot — 100% Local, Powered by Ollama

An intelligent HR Chatbot that answers employee questions using RAG (Retrieval-Augmented Generation) from company HR documents. Built with FastAPI, Streamlit, LangChain, and Ollama — completely local with zero external API dependencies.

## 🎯 Features

- **AI-Powered HR Assistant**: Answers questions about leave policies, salary, onboarding, and more
- **RAG Architecture**: Retrieves relevant information from uploaded HR documents
- **100% Local**: Uses Ollama for LLM and embeddings — no API keys needed
- **Multi-User Support**: Employee and Admin roles with JWT authentication
- **Document Management**: Upload PDF, DOCX, or TXT files for knowledge base
- **Chat History**: Persistent conversation history per session
- **Modern UI**: Clean Streamlit interface with sidebar navigation

## 📋 Prerequisites

- Python 3.11+
- PostgreSQL 15+ running locally
- Ollama installed: https://ollama.com/download

## 🚀 Ollama Setup

Pull the required models:

```bash
ollama pull llama3
ollama pull nomic-embed-text
```

Start Ollama (if not running automatically):

```bash
ollama serve
```

## 📦 Project Setup (Windows)

```bash
cd D:/chatbot
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` file:
- Set `SECRET_KEY` to any random 64-character string
- Set `COMPANY_NAME` to your company name
- Set `HR_EMAIL` to your HR email address

## 🗄️ PostgreSQL Setup

```sql
-- In psql:
CREATE USER hruser WITH PASSWORD 'hrpassword';
CREATE DATABASE hrbot_db OWNER hruser;
```

## 🏃 Running the Application

### Terminal 1 — Backend

```bash
cd D:/chatbot
venv\Scripts\activate
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

The backend will auto-create all database tables on first run.

### Terminal 2 — Frontend

```bash
cd D:/chatbot
venv\Scripts\activate
streamlit run frontend/app.py
```

## 🌐 Access the Application

Open your browser to: http://localhost:8501

## 📝 First Steps

1. **Register as Admin**: Create an account with role "admin"
2. **Upload HR Documents**: Go to "Upload Docs" and upload your HR policy documents (PDF, DOCX, TXT)
3. **Start Chatting**: Click "New Chat" and ask ARIA anything about HR policies

## 📁 Project Structure

```
D:/chatbot/
├── backend/
│   ├── main.py              # FastAPI application
│   ├── config.py            # Configuration from .env
│   ├── database.py          # SQLAlchemy setup
│   ├── models.py            # Database models
│   ├── schemas.py           # Pydantic schemas
│   ├── routers/             # API endpoints
│   │   ├── auth.py          # Authentication
│   │   ├── chat.py          # Chat functionality
│   │   └── documents.py     # Document management
│   ├── services/            # Business logic
│   │   ├── llm_service.py   # Ollama LLM
│   │   ├── rag_service.py   # RAG implementation
│   │   ├── vector_store.py  # ChromaDB integration
│   │   └── hr_prompt.py     # System prompt
│   └── utils/               # Utilities
│       ├── logger.py        # Logging setup
│       ├── auth_utils.py    # JWT & password hashing
│       └── helpers.py       # Helper functions
├── frontend/
│   ├── app.py               # Streamlit main app
│   ├── pages/
│   │   ├── chat.py          # Chat interface
│   │   ├── upload.py        # Document upload (admin)
│   │   └── history.py       # Chat history
│   └── components/
│       ├── sidebar.py       # Navigation sidebar
│       └── chat_bubble.py   # Message rendering
├── data/
│   └── hr_documents/        # Uploaded HR documents
├── vector_db/               # ChromaDB embeddings
├── logs/                    # Application logs
├── .env                     # Environment variables
├── .env.example             # Environment template
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🔐 Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OLLAMA_BASE_URL` | Ollama server URL | http://localhost:11434 |
| `LLM_MODEL` | LLM model name | llama3 |
| `EMBEDDING_MODEL` | Embedding model | nomic-embed-text |
| `DATABASE_URL` | PostgreSQL connection | postgresql://... |
| `SECRET_KEY` | JWT signing key | (required) |
| `ALGORITHM` | JWT algorithm | HS256 |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | Token expiry | 480 |
| `BACKEND_URL` | Backend URL | http://localhost:8000 |
| `VECTOR_DB_PATH` | ChromaDB path | ./vector_db |
| `HR_DOCS_PATH` | Documents path | ./data/hr_documents |
| `LOG_LEVEL` | Logging level | INFO |
| `COMPANY_NAME` | Company name | Your Company Name |
| `HR_EMAIL` | HR contact email | hr@yourcompany.com |

## 🛡️ Security Features

- Password hashing with bcrypt
- JWT-based authentication
- Role-based access control (employee/admin)
- CORS protection (localhost only)
- SQL injection prevention via SQLAlchemy ORM

## 🤖 ARIA's Capabilities

ARIA can help employees with:
- Leave policies (casual, sick, earned, maternity/paternity)
- Salary, payslips, PF, ESI, gratuity, TDS, reimbursements
- Onboarding: documentation, ID cards, system access
- Company holidays, working hours, WFH/hybrid policy
- Performance reviews, appraisals, promotion criteria
- Grievance redressal and escalation
- Exit process, full and final settlement, relieving letters

## 🐛 Troubleshooting

### Ollama Not Running
```
⚠️ Ollama is not running. Please start Ollama and try again.
```
**Solution**: Run `ollama serve` in a terminal

### Backend Not Running
```
⚠️ Backend server not running. Please start the backend first.
```
**Solution**: Start the FastAPI backend with `uvicorn backend.main:app --reload`

### PostgreSQL Connection Error
**Solution**: Ensure PostgreSQL is running and the database/user exists with correct credentials

### Port Already in Use
**Solution**: Change the port in the uvicorn/streamlit command or stop the conflicting process

## 📄 License

This project is provided as-is for internal HR use.

## 🤝 Support

For issues or questions, contact your system administrator.
