from sqlalchemy import Float, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class Transaction(Base):
    __tablename__ = "transactions"

    # Surrogate primary key so duplicate or non-unique rows never break ingestion
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    step: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    tx_type: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    name_orig: Mapped[str] = mapped_column(String(64), nullable=False)
    name_dest: Mapped[str] = mapped_column(String(64), nullable=False)
    is_fraud: Mapped[int] = mapped_column(Integer, index=True, nullable=False)


def get_engine(db_path: str = "data/fraud_transactions.db"):
    return create_engine(f"sqlite:///{db_path}", echo=False)


def init_db(db_path: str = "data/fraud_transactions.db") -> None:
    engine = get_engine(db_path)
    Base.metadata.create_all(engine)


def get_session(db_path: str = "data/fraud_transactions.db") -> Session:
    engine = get_engine(db_path)
    sessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    return sessionLocal()