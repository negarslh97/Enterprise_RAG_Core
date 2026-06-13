# Phase 2 — Storage Layer

## معماری کلی

```
storage/
├── orm_models.py          # SQLAlchemy ORM — نگاشت جداول به کلاس‌ها
├── db_context.py          # Engine، Session، Dependency FastAPI
├── repositories/
│   ├── base_repository.py    # Generic CRUD پایه
│   ├── doc_repository.py     # CRUD اسناد + tenant isolation
│   ├── chunk_repository.py   # CRUD chunk‌ها + bulk insert
│   ├── vector_repository.py  # pgvector upsert + ANN search
│   └── session_repository.py # لاگ session‌ها + بازخورد
└── migrations/
    ├── env.py             # اتصال Alembic به Settings
    ├── script.py.mako     # قالب فایل migration
    └── versions/
        └── 0001_initial.py  # migration اولیه
```

## راه‌اندازی

### ۱. اجرای دیتابیس
```bash
docker-compose up -d db
```

### ۲. اجرای Migrations
```bash
# نصب alembic
pip install alembic asyncpg psycopg2-binary pgvector sqlalchemy

# اجرای migration
alembic upgrade head

# مشاهده وضعیت
alembic current
alembic history
```

### ۳. ساخت migration جدید (پس از تغییر ORM)
```bash
# autogenerate — تشخیص خودکار تغییرات
alembic revision --autogenerate -m "add_new_column_to_documents"

# migration دستی
alembic revision -m "custom_change"
```

### ۴. Rollback
```bash
# برگشت یک قدم
alembic downgrade -1

# برگشت به ابتدا
alembic downgrade base
```

## اصول طراحی

### Tenant Isolation
تمام query‌ها `tenant_id` را به‌صورت اجباری فیلتر می‌کنند.
هیچ Repository‌ای بدون `tenant_id` داده برنمی‌گرداند.

### ORM ↔ Domain Separation
- **Domain Models** (`core/models/domain.py`): برای business logic و API
- **ORM Models** (`storage/orm_models.py`): برای ذخیره‌سازی
- تبدیل با `to_domain()` و `from_domain()` انجام می‌شود

### Repository Pattern
لایه‌های بالاتر (ingestion, retrieval, api) مستقیماً با SQLAlchemy کار نمی‌کنند.
فقط با Domain Models و Repository interfaces ارتباط دارند.

### pgvector Index
```sql
-- IVFFLAT برای جستجوی تقریبی سریع
CREATE INDEX ON embeddings USING ivfflat (vector vector_cosine_ops) WITH (lists = 100);

-- برای datasets بزرگ‌تر از 1M رکورد — HNSW را در نظر بگیرید:
CREATE INDEX ON embeddings USING hnsw (vector vector_cosine_ops);
```

## اجرای تست‌ها

```bash
# unit tests (بدون DB)
pytest tests/unit/ -v

# integration tests (نیاز به DB)
docker-compose up -d db
pytest tests/integration/ -v --integration
```
