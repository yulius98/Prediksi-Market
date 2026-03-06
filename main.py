import yfinance as yf
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from matplotlib.ticker import FuncFormatter
from sklearn.preprocessing import MinMaxScaler
from typing import List, Optional, Tuple, Any
try:
    import tensorflow as tf
    from tensorflow import keras

    Sequential = keras.models.Sequential
    load_model = keras.models.load_model
    LSTM = keras.layers.LSTM
    Dense = keras.layers.Dense
    Dropout = keras.layers.Dropout
    EarlyStopping = keras.callbacks.EarlyStopping
    ReduceLROnPlateau = keras.callbacks.ReduceLROnPlateau
    Adam = keras.optimizers.Adam

    TENSORFLOW_AVAILABLE = True
except Exception as e:
    print("❌ TensorFlow tidak tersedia:", e)
    print("Install dengan: pip install tensorflow")

    TENSORFLOW_AVAILABLE = False

    Sequential = type(None)
    load_model = type(None)
    LSTM = type(None)
    Dense = type(None)
    Dropout = type(None)
    EarlyStopping = type(None)
    ReduceLROnPlateau = type(None)
    Adam = type(None)
import datetime
import sqlite3
import os
import pickle
import json
import logging
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============ KONFIGURASI ============
data_source = 'yfinance'    # 'yfinance', 'coingecko', atau 'binance'
symbol = 'BBRI.JK'           # yfinance: 'AAPL', 'BTC-USD' | binance: 'BTCUSDT' | coingecko: 'bitcoin'
look_back = 60               # Panjang input historis (diperbesar untuk akurasi 98%)
days_ahead = 3               # Prediksi 3 hari (diperkecil untuk akurasi maksimal)
# ====================================

# ============ KONSTANTA HIPERPARAMETER ============
LEARNING_RATE = 0.001
MAX_EPOCHS = 50
BATCH_SIZE = 16
TRAIN_SPLIT_RATIO = 0.8
VALIDATION_SPLIT_RATIO = 0.2
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_PATIENCE = 5
REDUCE_LR_FACTOR = 0.5
MIN_LR = 0.0001
DROPOUT_RATE_1 = 0.3
DROPOUT_RATE_2 = 0.3
DROPOUT_RATE_3 = 0.2
LSTM_UNITS_1 = 128
LSTM_UNITS_2 = 64
LSTM_UNITS_3 = 32
DENSE_UNITS = 16
FINE_TUNE_EPOCHS = 10
# ==================================================

# --------- Ambil Data Fundamental dari yfinance ---------
def get_fundamental_data_yfinance(symbol):
    try:
        print(f"Mengunduh data fundamental {symbol} dari Yahoo Finance...")
        ticker = yf.Ticker(symbol)
        # Ambil EPS (Earnings Per Share) trailing twelve months (ttm)
        eps = ticker.info.get('trailingEps', None)
        # Ambil P/E ratio (price to earnings ratio) trailing twelve months (ttm)
        pe_ratio = ticker.info.get('trailingPE', None)
        if eps is None or pe_ratio is None:
            # Gunakan nilai default jika data tidak tersedia
            eps = eps or 1000.0  # Default EPS
            pe_ratio = pe_ratio or 10.0  # Default P/E
            print(f"Warning: Menggunakan data fundamental default - EPS: {eps}, P/E: {pe_ratio}")
        
        # Buat DataFrame dengan tanggal index sama dengan harga, isi dengan nilai EPS dan P/E yang sama (forward fill)
        # Karena data fundamental biasanya kuartalan, kita buat dataframe dengan tanggal harian dan isi dengan nilai yang sama
        df_fundamental = pd.DataFrame(index=pd.date_range(start='2019-01-01', end=datetime.datetime.today()))
        df_fundamental['EPS'] = eps
        df_fundamental['PE_Ratio'] = pe_ratio
        print(f"Data fundamental berhasil diunduh: EPS={eps}, P/E={pe_ratio}")
        return df_fundamental
    except Exception as e:
        print(f"Error mengunduh data fundamental dari Yahoo Finance: {e}")
        # Return default values
        df_fundamental = pd.DataFrame(index=pd.date_range(start='2019-01-01', end=datetime.datetime.today()))
        df_fundamental['EPS'] = 1000.0
        df_fundamental['PE_Ratio'] = 10.0
        return df_fundamental

# --------- Ambil Data Berdasarkan Sumber ---------
def get_data_yfinance(symbol):
    try:
        print(f"Mengunduh data teknical {symbol} dari Yahoo Finance...")
        df = yf.download(symbol, start='2019-01-01', progress=False)
        if df is None or df.empty:
            raise ValueError(f"Data untuk {symbol} tidak ditemukan atau kosong")
        
        # Fix: Handle MultiIndex columns from yfinance
        if isinstance(df.columns, pd.MultiIndex):
            # Flatten the MultiIndex columns
            df.columns = df.columns.droplevel(1)
        
        print(f"Berhasil mengunduh {len(df)} baris data")
        return df[['Close']]
    except Exception as e:
        print(f"Error mengunduh dari Yahoo Finance: {e}")
        raise

def get_data_binance(symbol):
    try:
        print(f"Mengunduh data {symbol} dari Binance...")
        url = f'https://api.binance.com/api/v3/klines?symbol={symbol}&interval=1d&limit=1000'
        res = requests.get(url, timeout=10).json()
        if 'code' in res:  # Error response dari Binance
            raise ValueError(f"Error dari Binance API: {res}")
        # Pastikan res adalah list of list sebelum menambahkan columns
        if isinstance(res, list) and all(isinstance(row, list) for row in res):
            df = pd.DataFrame(res, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_asset_volume', 'number_of_trades',
                'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
            ])
        else:
            raise ValueError(f"Format data Binance tidak sesuai: {res}")
        df['Date'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('Date', inplace=True)
        df['Close'] = df['close'].astype(float)
        print(f"Berhasil mengunduh {len(df)} baris data")
        return df[['Close']]
    except Exception as e:
        print(f"Error mengunduh dari Binance: {e}")
        raise

def get_data_coingecko(symbol):
    try:
        print(f"Mengunduh data {symbol} dari CoinGecko...")
        coin_ids = {
            'bitcoin': 'bitcoin',
            'ethereum': 'ethereum',
            'dogecoin': 'dogecoin'
        }
        if symbol not in coin_ids:
            raise ValueError(f"Symbol {symbol} tidak didukung CoinGecko. Gunakan: {list(coin_ids.keys())}")
        
        # Gunakan 365 hari untuk akurasi maksimal
        url = f'https://api.coingecko.com/api/v3/coins/{coin_ids[symbol]}/market_chart?vs_currency=usd&days=365'
        res = requests.get(url, timeout=10).json()
        if 'error' in res:
            raise ValueError(f"Error dari CoinGecko API: {res}")
        prices = res['prices']
        df = pd.DataFrame(prices, columns=['timestamp', 'Close'])
        df['Date'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('Date', inplace=True)
        print(f"Berhasil mengunduh {len(df)} baris data")
        print(f"Harga terbaru: ${df['Close'].iloc[-1]:.2f}")
        print(f"Range harga: ${df['Close'].min():.2f} - ${df['Close'].max():.2f}")
        return df[['Close']]
    except Exception as e:
        print(f"Error mengunduh dari CoinGecko: {e}")
        raise

def load_data(source, symbol):
    print(f"Memuat data dari sumber: {source}")
    try:
        if source == 'yfinance':
            return get_data_yfinance(symbol)
        elif source == 'binance':
            return get_data_binance(symbol)
        elif source == 'coingecko':
            return get_data_coingecko(symbol)
        else:
            raise ValueError('Sumber data tidak valid. Pilih: yfinance, binance, atau coingecko')
    except Exception as e:
        print(f"Gagal memuat data dari {source}: {e}")
        
        # Coba sumber alternatif jika Yahoo Finance gagal
        if source == 'yfinance' and symbol == 'BTC-USD':
            print("Mencoba Binance sebagai alternatif...")
            try:
                return get_data_binance('BTCUSDT')
            except:
                print("Mencoba CoinGecko sebagai alternatif...")
                return get_data_coingecko('bitcoin')
        
        raise

# --------- Tambahkan RSI, MACD, Bollinger Bands & SMA ---------
def add_indicators(df):
    # RSI (Relative Strength Index)
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    avg_gain = up.rolling(14).mean()
    avg_loss = down.rolling(14).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # MACD (Moving Average Convergence Divergence)
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    
    # Bollinger Bands
    sma20 = df['Close'].rolling(20).mean()
    std20 = df['Close'].rolling(20).std()
    df['BB_Upper'] = sma20 + (std20 * 2)
    df['BB_Lower'] = sma20 - (std20 * 2)
    df['BB_Middle'] = sma20
    
    # Simple Moving Averages
    df['SMA_10'] = df['Close'].rolling(10).mean()
    df['SMA_50'] = df['Close'].rolling(50).mean()
    
    # Price momentum
    df['Price_Change'] = df['Close'].pct_change()
    df['Volume_MA'] = df['Close'].rolling(10).mean()  # Volume proxy

    df.dropna(inplace=True)
    return df

# --------- Buat Data Time-Series untuk Prediksi Multi Hari ---------
def create_multistep_dataset(data, look_back, forecast_horizon):
    X, y = [], []
    for i in range(look_back, len(data) - forecast_horizon + 1):
        X.append(data[i - look_back:i])
        y.append(data[i:i + forecast_horizon, 0])  # hanya kolom Close
    return np.array(X), np.array(y)

# --------- Database dan Model Management ---------
def init_database():
    """Inisialisasi database untuk menyimpan riwayat training"""
    conn = sqlite3.connect('model_history.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS training_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            model_name TEXT NOT NULL,
            train_date TEXT NOT NULL,
            accuracy REAL,
            mse REAL,
            rmse REAL,
            mae REAL,
            epochs_trained INTEGER,
            look_back INTEGER,
            days_ahead INTEGER,
            features TEXT,
            model_path TEXT,
            scaler_path TEXT,
            notes TEXT
        )
    ''')
    
    conn.commit()
    conn.close()
    print("✅ Database diinisialisasi")

def save_model_to_db(symbol, model, scaler, accuracy, mse, rmse, mae, epochs_trained, features):
    """Simpan model dan metadata ke database"""
    try:
        # Buat folder models jika belum ada
        os.makedirs('models', exist_ok=True)
        os.makedirs('scalers', exist_ok=True)
        
        # Generate nama file unik berdasarkan timestamp
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"{symbol.replace('.', '_')}_{timestamp}"  # Fix: Replace dots in symbol
        
        # Simpan model
        model_path = f"models/{model_name}.h5"
        model.save(model_path)
        
        # Simpan scaler
        scaler_path = f"scalers/{model_name}_scaler.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        
        # Simpan ke database
        conn = sqlite3.connect('model_history.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO training_history 
            (symbol, model_name, train_date, accuracy, mse, rmse, mae, epochs_trained, 
             look_back, days_ahead, features, model_path, scaler_path, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            symbol, model_name, datetime.datetime.now().isoformat(),
            accuracy, mse, rmse, mae, epochs_trained,
            look_back, days_ahead, json.dumps(features),
            model_path, scaler_path, f"Training completed on {datetime.datetime.now()}"
        ))
        
        conn.commit()
        conn.close()
        
        print(f"✅ Model berhasil disimpan: {model_name}")
        print(f"📁 Model path: {model_path}")
        print(f"📁 Scaler path: {scaler_path}")
        
        return model_name
        
    except Exception as e:
        print(f"❌ Error menyimpan model: {e}")
        return None

def load_model_from_db(model_name=None, symbol=None, get_best=False):
    """Muat model dari database"""
    try:
        conn = sqlite3.connect('model_history.db')
        cursor = conn.cursor()
        
        if model_name:
            # Load model spesifik berdasarkan nama
            cursor.execute('''
                SELECT model_path, scaler_path, features, look_back, days_ahead, accuracy
                FROM training_history WHERE model_name = ?
            ''', (model_name,))
        elif get_best and symbol:
            # Load model terbaik untuk symbol tertentu
            cursor.execute('''
                SELECT model_path, scaler_path, features, look_back, days_ahead, accuracy, model_name
                FROM training_history WHERE symbol = ?
                ORDER BY accuracy DESC LIMIT 1
            ''', (symbol,))
        else:
            raise ValueError("Harus specify model_name atau (symbol + get_best=True)")
        
        result = cursor.fetchone()
        conn.close()
        
        if not result:
            print("❌ Model tidak ditemukan")
            return None, None, None, None, None
        
        model_path, scaler_path, features_json, look_back_db, days_ahead_db = result[:5]
        
        # Check if files exist
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            print(f"❌ File model tidak ditemukan: {model_path} atau {scaler_path}")
            return None, None, None, None, None
        
        # Load model dan scaler
        model = load_model(model_path)
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        
        features = json.loads(features_json)
        
        if get_best:
            accuracy, model_name = result[5], result[6]
            print(f"✅ Model terbaik dimuat: {model_name} (Akurasi: {accuracy:.1f}%)")
        else:
            print(f"✅ Model dimuat: {model_name}")
        
        return model, scaler, features, look_back_db, days_ahead_db
        
    except Exception as e:
        print(f"❌ Error memuat model: {e}")
        return None, None, None, None, None

def show_training_history(symbol=None, limit=10):
    """Tampilkan riwayat training"""
    try:
        conn = sqlite3.connect('model_history.db')
        
        if symbol:
            query = '''
                SELECT model_name, symbol, train_date, accuracy, mse, rmse, mae
                FROM training_history WHERE symbol = ?
                ORDER BY train_date DESC LIMIT ?
            '''
            df = pd.read_sql_query(query, conn, params=[symbol, str(limit)])
        else:
            query = '''
                SELECT model_name, symbol, train_date, accuracy, mse, rmse, mae
                FROM training_history
                ORDER BY train_date DESC LIMIT ?
            '''
            df = pd.read_sql_query(query, conn, params=[str(limit)])
        
        conn.close()
        
        if df.empty:
            print("❌ Tidak ada riwayat training")
            return None
        
        print(f"\n=== RIWAYAT TRAINING {'untuk ' + symbol if symbol else ''} ===")
        print(df.to_string(index=False))
        
        return df
        
    except Exception as e:
        print(f"❌ Error menampilkan riwayat: {e}")
        return None

def use_pretrained_model():
    """Gunakan model yang sudah dilatih sebelumnya"""
    print("\n=== GUNAKAN MODEL YANG SUDAH DILATIH ===")
    
    # Tampilkan riwayat untuk symbol saat ini
    history = show_training_history(symbol, limit=5)
    
    if history is None or history.empty:
        print("❌ Tidak ada model yang tersimpan untuk symbol ini")
        return None, None, None, None, None
    
    print(f"\nPilihan:")
    print("1. Gunakan model terbaik (akurasi tertinggi)")
    print("2. Pilih model spesifik")
    print("3. Training baru")
    
    choice = input("Pilih opsi (1-3): ").strip()
    
    if choice == "1":
        return load_model_from_db(symbol=symbol, get_best=True)
    elif choice == "2":
        model_name = input("Masukkan nama model: ").strip()
        return load_model_from_db(model_name=model_name)
    else:
        return None, None, None, None, None

# --------- Prediksi Masa Depan ---------
def predict_future_prices(model, scaler, last_data, features, days_ahead, actual_days=5):
    """Prediksi harga untuk hari-hari mendatang"""
    try:
        print(f"\n🔮 Memprediksi harga untuk {actual_days} hari ke depan...")

        # Ensure look_back is not None
        if look_back is None:
            raise ValueError("look_back tidak boleh None")

        # Ambil data terakhir sesuai look_back
        if len(last_data) < look_back:
            raise ValueError(f"Data tidak cukup untuk prediksi. Butuh {look_back} hari, tersedia {len(last_data)}")

        # Siapkan input untuk prediksi
        input_data = last_data[-look_back:][features].values
        input_scaled = scaler.transform(input_data)

        future_predictions = []
        current_input = input_scaled.copy()

        # Prediksi step by step
        for day in range(actual_days):
            # Reshape untuk model
            model_input = current_input.reshape(1, look_back, len(features))
            
            # Prediksi
            pred_scaled = model.predict(model_input, verbose=0)
            pred_scaled_flat = pred_scaled.flatten()
            pred_price_scaled = pred_scaled_flat[-1] if days_ahead > 1 else pred_scaled_flat[0]
            
            # Convert back to original scale
            pred_full = np.zeros((1, len(features)))
            pred_full[0, 0] = pred_price_scaled
            pred_price = scaler.inverse_transform(pred_full)[0, 0]
            
            future_predictions.append(pred_price)
            
            # Update input untuk prediksi berikutnya
            # Gunakan prediksi sebagai input baru, features lain diambil dari rata-rata
            new_row = current_input[-1].copy()
            new_row[0] = pred_price_scaled  # Update harga
            
            # Shift data dan tambahkan prediksi baru
            current_input = np.vstack([current_input[1:], new_row])
        
        return future_predictions
        
    except Exception as e:
        print(f"❌ Error dalam prediksi masa depan: {e}")
        return []
    
# --------- Fair Value Analysis ---------
def calculate_fair_value(symbol, current_price, eps, pe_ratio, market_data=None):
    """Hitung harga wajar saham berdasarkan berbagai metode"""
    try:
        print(f"\n💰 ANALISIS HARGA WAJAR {symbol.upper()} 💰")
        print("-" * 50)
        
        fair_values = {}
        
        # Method 1: P/E Ratio Industry Average
        if eps and pe_ratio:
            # Asumsi P/E industri perbankan Indonesia: 8-15
            industry_pe_low = 8.0
            industry_pe_avg = 12.0
            industry_pe_high = 15.0
            
            fair_value_pe_low = eps * industry_pe_low
            fair_value_pe_avg = eps * industry_pe_avg
            fair_value_pe_high = eps * industry_pe_high
            
            fair_values['PE_Conservative'] = fair_value_pe_low
            fair_values['PE_Average'] = fair_value_pe_avg
            fair_values['PE_Optimistic'] = fair_value_pe_high
            
            print(f"📊 METODE P/E RATIO:")
            print(f"   EPS saat ini: Rp{eps:.2f}")
            print(f"   P/E saat ini: {pe_ratio:.2f}")
            print(f"   Fair Value (P/E 8.0): Rp{fair_value_pe_low:,.0f}")
            print(f"   Fair Value (P/E 12.0): Rp{fair_value_pe_avg:,.0f}")
            print(f"   Fair Value (P/E 15.0): Rp{fair_value_pe_high:,.0f}")
        
        # Method 2: Price to Book Value (simplified)
        if market_data is not None and 'bookValue' in market_data and market_data['bookValue'] is not None:
            book_value = market_data['bookValue']
            # Banking industry average P/B: 1.0-2.5
            pb_low = 1.0
            pb_avg = 1.5
            pb_high = 2.5
            
            fair_value_pb_low = book_value * pb_low
            fair_value_pb_avg = book_value * pb_avg
            fair_value_pb_high = book_value * pb_high
            
            fair_values['PB_Conservative'] = fair_value_pb_low
            fair_values['PB_Average'] = fair_value_pb_avg
            fair_values['PB_Optimistic'] = fair_value_pb_high
            
            print(f"\n📈 METODE PRICE-TO-BOOK:")
            print(f"   Book Value: Rp{book_value:.2f}")
            print(f"   Fair Value (P/B 1.0): Rp{fair_value_pb_low:,.0f}")
            print(f"   Fair Value (P/B 1.5): Rp{fair_value_pb_avg:,.0f}")
            print(f"   Fair Value (P/B 2.5): Rp{fair_value_pb_high:,.0f}")
        
        # Method 3: Dividend Discount Model (simplified)
        if market_data is not None and 'dividendYield' in market_data and market_data['dividendYield'] is not None:
            dividend_yield = market_data['dividendYield']
            if dividend_yield > 0:
                required_return = 0.12  # 12% required return
                growth_rate = 0.05  # 5% growth assumption
                
                if required_return > growth_rate:
                    annual_dividend = current_price * (dividend_yield / 100)
                    fair_value_ddm = annual_dividend * (1 + growth_rate) / (required_return - growth_rate)
                    fair_values['DDM'] = fair_value_ddm
                    
                    print(f"\n💵 METODE DIVIDEND DISCOUNT:")
                    print(f"   Dividend Yield: {dividend_yield:.2f}%")
                    print(f"   Fair Value (DDM): Rp{fair_value_ddm:,.0f}")
        
        # Calculate average fair value
        if fair_values:
            avg_fair_value = sum(fair_values.values()) / len(fair_values)
            fair_values['Average'] = avg_fair_value
            
            print(f"\n🎯 RINGKASAN HARGA WAJAR:")
            print(f"   Harga saat ini: Rp{current_price:,.0f}")
            print(f"   Rata-rata Fair Value: Rp{avg_fair_value:,.0f}")
            
            # Investment recommendation
            margin_of_safety = (avg_fair_value - current_price) / avg_fair_value * 100
            
            print(f"   Margin of Safety: {margin_of_safety:+.1f}%")
            
            if margin_of_safety > 20:
                recommendation = "🟢 STRONG BUY"
                reason = "Harga sangat undervalued"
            elif margin_of_safety > 10:
                recommendation = "🟡 BUY"
                reason = "Harga undervalued"
            elif margin_of_safety > -10:
                recommendation = "🔵 HOLD"
                reason = "Harga fair/sedikit overvalued"
            elif margin_of_safety > -20:
                recommendation = "🟠 WEAK SELL"
                reason = "Harga overvalued"
            else:
                recommendation = "🔴 STRONG SELL"
                reason = "Harga sangat overvalued"
            
            print(f"\n📋 REKOMENDASI INVESTASI:")
            print(f"   {recommendation}")
            print(f"   Alasan: {reason}")
            
            # Risk assessment
            print(f"\n⚠️  ANALISIS RISIKO:")
            if margin_of_safety > 15:
                print("   ✅ Risiko rendah - Good margin of safety")
            elif margin_of_safety > 0:
                print("   ⚠️  Risiko sedang - Limited upside potential")
            else:
                print("   ❌ Risiko tinggi - Potential downside")
        else:
            print("⚠️ Tidak dapat menghitung fair value dengan data yang tersedia")
        
        return fair_values
        
    except Exception as e:
        print(f"❌ Error dalam analisis harga wajar: {e}")
        return {}

def get_extended_fundamental_data(symbol):
    """Ambil data fundamental tambahan untuk analisis fair value"""
    try:
        print(f"\n📊 Mengambil data fundamental tambahan untuk {symbol}...")
        ticker = yf.Ticker(symbol)
        info = ticker.info
        
        extended_data = {
            'bookValue': info.get('bookValue', None),
            'dividendYield': info.get('dividendYield', None),
            'marketCap': info.get('marketCap', None),
            'priceToBook': info.get('priceToBook', None),
            'returnOnEquity': info.get('returnOnEquity', None),
            'debtToEquity': info.get('debtToEquity', None),
            'currentRatio': info.get('currentRatio', None),
            'revenue': info.get('totalRevenue', None),
            'netIncome': info.get('netIncomeToCommon', None)
        }
        
        print(f"📊 DATA FUNDAMENTAL TAMBAHAN:")
        data_found = False
        for key, value in extended_data.items():
            if value is not None:
                data_found = True
                if key in ['marketCap', 'revenue', 'netIncome']:
                    print(f"   {key}: Rp{value:,.0f}")
                elif key in ['dividendYield', 'returnOnEquity']:
                    print(f"   {key}: {value:.2f}%")
                else:
                    print(f"   {key}: {value:.2f}")
        
        if not data_found:
            print("   ⚠️ Data fundamental tambahan tidak tersedia")
        
        return extended_data
        
    except Exception as e:
        print(f"❌ Error mengambil data fundamental tambahan: {e}")
        return {}

# --------- Main Program ---------
def main(use_existing_model: bool = False, retrain_model: bool = False, save_model: bool = True) -> None:
    # Pindahkan deklarasi global ke awal fungsi
    global look_back, days_ahead

    print("=== SISTEM PREDIKSI HARGA CRYPTO/SAHAM ===")
    print(f"Sumber data: {data_source}")
    print(f"Symbol: {symbol}")
    print(f"Look back: {look_back} hari")
    print(f"Prediksi: {days_ahead} hari ke depan")
    print("-" * 50)

    # Inisialisasi database
    try:
        init_database()
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        print("❌ Gagal menginisialisasi database")
        return

    # Gunakan parameter atau default
    use_existing = use_existing_model

    pretrained_model = None
    pretrained_scaler = None
    pretrained_features = None
    retrain = False

    if use_existing:
        pretrained_model, pretrained_scaler, pretrained_features, look_back_db, days_ahead_db = use_pretrained_model()

        if pretrained_model is not None:
            # Update konfigurasi sesuai model yang dimuat
            look_back = look_back_db
            days_ahead = days_ahead_db
            print(f"📊 Menggunakan konfigurasi model: look_back={look_back}, days_ahead={days_ahead}")

    # Load data
    df = load_data(data_source, symbol)
    print(f"Data mentah berhasil dimuat: {len(df)} baris")

    if df.empty:
        raise ValueError("Data kosong! Tidak dapat melanjutkan.")

    # Ambil data fundamental dan gabungkan dengan data harga
    if data_source == 'yfinance':
        df_fundamental = get_fundamental_data_yfinance(symbol)
        
        # Ensure both dataframes have single-level datetime index
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        if not isinstance(df_fundamental.index, pd.DatetimeIndex):
            df_fundamental.index = pd.to_datetime(df_fundamental.index)
        
        # Gabungkan berdasarkan index tanggal, forward fill untuk mengisi nilai fundamental yang sama sepanjang hari
        df = df.join(df_fundamental, how='left')
        
        # Fix: Handle NaN values properly
        df['EPS'] = df['EPS'].fillna(method='ffill').fillna(df['EPS'].mean())
        df['PE_Ratio'] = df['PE_Ratio'].fillna(method='ffill').fillna(df['PE_Ratio'].mean())

    df = add_indicators(df)
    print(f"Data setelah menambahkan indikator: {len(df)} baris")

    if len(df) < look_back + days_ahead:
        raise ValueError(f"Data tidak cukup! Butuh minimal {look_back + days_ahead} baris, hanya ada {len(df)}")

    # Gunakan features dari model yang dimuat atau default
    if pretrained_features:
        features = pretrained_features
        print(f"🔄 Menggunakan features dari model yang dimuat: {len(features)} features")
    else:
        if data_source == 'yfinance':
            features = ['Close', 'RSI', 'MACD', 'BB_Upper', 'BB_Lower', 'BB_Middle', 'SMA_10', 'SMA_50', 'Price_Change', 'Volume_MA', 'EPS', 'PE_Ratio']
        else:
            features = ['Close', 'RSI', 'MACD', 'BB_Upper', 'BB_Lower', 'BB_Middle', 'SMA_10', 'SMA_50', 'Price_Change', 'Volume_MA']
        print(f"🆕 Menggunakan features default: {len(features)} features")

    print(f"Features: {features}")

    # Validasi features exist in dataframe
    missing_features = [f for f in features if f not in df.columns]
    if missing_features:
        print(f"⚠️ Warning: Features tidak ditemukan: {missing_features}")
        features = [f for f in features if f in df.columns]
        print(f"Menggunakan features yang tersedia: {features}")

    # Validasi data sebelum scaling
    print("Mengecek data...")
    print(f"Range data Close: {float(df['Close'].min()):.2f} - {float(df['Close'].max()):.2f}")
    print(f"Data NaN: {df[features].isna().sum().sum()}")

    # Handle any remaining NaN values
    df[features] = df[features].fillna(method='ffill').fillna(method='bfill')

    # Ensure no NaN values remain
    if df[features].isna().any().any():
        print("Warning: Still have NaN values after filling, replacing with 0")
        df[features] = df[features].fillna(0)

    # Gunakan scaler dari model yang dimuat atau buat baru
    if pretrained_scaler:
        scaler = pretrained_scaler
        scaled = scaler.transform(df[features])  # Gunakan transform, bukan fit_transform
        print("🔄 Menggunakan scaler dari model yang dimuat")
    else:
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(df[features])
        print("🆕 Membuat scaler baru")

    X_data, y_data = create_multistep_dataset(scaled, look_back, days_ahead)
    print(f"Dataset dibuat: X_data={X_data.shape}, y_data={y_data.shape}")

    if X_data.size == 0 or y_data.size == 0:
        raise ValueError("Dataset kosong setelah preprocessing!")

    # Split train/test
    train_size = int(len(X_data) * 0.8)
    X_train, y_train = X_data[:train_size], y_data[:train_size]
    X_test, y_test = X_data[train_size:], y_data[train_size:]

    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")

    # Gunakan model yang dimuat atau buat baru
    if pretrained_model:
        model = pretrained_model
        print("🔄 Menggunakan model yang sudah dilatih")

        # Opsi untuk training tambahan
        if retrain_model:
            print("🔄 Melakukan fine-tuning pada model yang ada...")
            # Training dengan epochs lebih sedikit untuk fine-tuning
            history = model.fit(
                X_train, y_train,
                epochs=10,  # Lebih sedikit epochs untuk fine-tuning
                batch_size=16,
                validation_split=0.2,
                verbose=1
            )
            epochs_trained = 10
            retrain = True
        else:
            epochs_trained = 0  # Tidak ada training tambahan
    else:
        # Buat model baru
        print("\n🆕 Membangun model LSTM baru...")

        # Check if TensorFlow is available
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow tidak tersedia. Silakan install dengan: pip install tensorflow")

        model = Sequential()

        # Layer 1: LSTM dengan return_sequences=True untuk stacking
        model.add(LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
        model.add(Dropout(0.3))  # Dropout untuk mencegah overfitting

        # Layer 2: LSTM kedua
        model.add(LSTM(64, return_sequences=True))
        model.add(Dropout(0.3))

        # Layer 3: LSTM final
        model.add(LSTM(32))
        model.add(Dropout(0.2))

        # Dense layers
        model.add(Dense(16, activation='relu'))
        model.add(Dense(days_ahead))

        # Compile dengan learning rate yang disesuaikan
        optimizer = Adam(learning_rate=0.001)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

        print("Model summary:")
        model.summary()

        # Training dengan Callbacks untuk Akurasi Maksimal
        print(f"\nMemulai training baru...")
        print("Menggunakan EarlyStopping dan ReduceLROnPlateau...")

        # Callbacks untuk optimasi training
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )

        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.0001,
            verbose=1
        )

        callbacks = [early_stopping, reduce_lr]

        # Training dengan validation split
        history = model.fit(
            X_train, y_train,
            epochs=50,  # Lebih banyak epochs
            batch_size=16,  # Batch size optimal
            validation_split=0.2,  # 20% untuk validasi
            callbacks=callbacks,
            verbose=1
        )
        epochs_trained = len(history.history['loss'])

    # Prediksi
    print("\nMelakukan prediksi...")
    predicted = model.predict(X_test)

    # Balikkan ke skala asli
    print("Mengkonversi hasil prediksi ke skala asli...")
    # Fix scaler.inverse_transform input shape for predicted and actual values
    predicted_reshaped = np.zeros((predicted.shape[0], len(features)))
    predicted_reshaped[:, 0] = predicted[:, 0] if days_ahead > 1 else predicted[:, 0]
    predicted_rescaled = scaler.inverse_transform(predicted_reshaped)[:, 0]

    actual_reshaped = np.zeros((y_test.shape[0], len(features)))
    actual_reshaped[:, 0] = y_test[:, 0] if days_ahead > 1 else y_test[:, 0]
    actual_rescaled = scaler.inverse_transform(actual_reshaped)[:, 0]

    # Fix Pylance error: "__getitem__" method not defined on type "int"
    # This error likely comes from code using indexing on an int variable.
    # Check for any such usage and fix accordingly.

    # Hitung akurasi
    mse = np.mean((predicted_rescaled - actual_rescaled) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predicted_rescaled - actual_rescaled))
    accuracy = max(0, (1 - mae/np.mean(actual_rescaled)) * 100)  # Ensure non-negative

    print(f"\n=== HASIL EVALUASI ===")
    print(f"MSE: {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")
    print(f"Harga rata-rata: {np.mean(actual_rescaled):.2f}")
    print(f"Akurasi relatif: {accuracy:.1f}%")

    # Simpan model jika training baru atau ada improvement
    save_model_prompt = False

    if not pretrained_model:
        # Model baru, selalu tawarkan save
        save_model_prompt = True
    elif retrain:
        # Fine-tuning, tawarkan save jika ada improvement
        save_model_prompt = True

    if save_model_prompt:
        if save_model:
            model_name = save_model_to_db(
                symbol=symbol,
                model=model,
                scaler=scaler,
                accuracy=accuracy,
                mse=mse,
                rmse=rmse,
                mae=mae,
                epochs_trained=epochs_trained,
                features=features
            )
            if model_name:
                print(f"✅ Model berhasil disimpan dengan nama: {model_name}")

    # Prediksi masa depan
    future_prices = predict_future_prices(model, scaler, df, features, days_ahead, actual_days=5)
    
    if future_prices:
        print(f"\n🔮 PREDIKSI HARGA 5 HARI KE DEPAN:")
        today = datetime.datetime.now()
        for i, price in enumerate(future_prices, 1):
            future_date = today + datetime.timedelta(days=i)
            print(f"Hari {i} ({future_date.strftime('%Y-%m-%d')}): Rp{price:.2f}")
            
    # Fair Value Analysis
    if data_source == 'yfinance':
        print(f"\n" + "="*60)
        extended_data = get_extended_fundamental_data(symbol)
        current_price = float(df['Close'].iloc[-1])
        eps = float(df['EPS'].iloc[-1])
        pe_ratio = float(df['PE_Ratio'].iloc[-1])
        
        fair_values = calculate_fair_value(symbol, current_price, eps, pe_ratio, extended_data)
        print("="*60)        

    # Plot hasil
    print("\nMembuat grafik...")
    plt.figure(figsize=(15, 10))

    # Subplot 1: Prediksi vs Actual
    plt.subplot(2, 1, 1)
    
    # Ambil tanggal yang sesuai dengan data test
    test_dates = df.index[-(len(actual_rescaled)):]

    # Plot dengan tanggal asli
    plt.plot(test_dates, actual_rescaled, label='Actual Price', alpha=0.8, linewidth=2, color='blue')
    plt.plot(test_dates, predicted_rescaled, label='Predicted Price', alpha=0.8, linewidth=2, color='red')

    plt.title(f'Prediksi Harga {symbol.upper()} - Model LSTM Advanced', fontsize=16, fontweight='bold')
    plt.xlabel('Tanggal Transaksi', fontsize=12)
    plt.ylabel(f'Harga {symbol.upper()} (Rp)', fontsize=12)

    # Format sumbu Y untuk menampilkan harga dalam format currency
    plt.gca().yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'Rp{x:,.0f}'))

    # Format sumbu X untuk tanggal dengan format YYYY-MM-DD
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))

    # Atur jumlah tanggal yang ditampilkan untuk menghindari overlap
    num_dates = min(10, len(test_dates))
    test_dates_len = len(test_dates)
    date_step = max(1, test_dates_len // num_dates)
    plt.gca().xaxis.set_major_locator(mdates.DayLocator(interval=date_step))

    # Rotasi label untuk keterbacaan
    plt.xticks(rotation=45, ha='right')

    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)

    # Tampilkan statistik di grafik
    stats_text = f'MAE: Rp{mae:.2f}\nRMSE: Rp{rmse:.2f}\nAkurasi: {accuracy:.1f}%'
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # Subplot 2: Prediksi Masa Depan
    if future_prices:
        plt.subplot(2, 1, 2)
        
        # Gabungkan data historis terbaru dengan prediksi
        last_prices = df['Close'].tail(10).values
        last_dates = df.index[-10:]
        
        future_dates = [datetime.datetime.now() + datetime.timedelta(days=i) for i in range(1, len(future_prices)+1)]
        
        # Plot data historis terbaru
        plt.plot(last_dates, last_prices, label='Historical Price', color='blue', linewidth=2)
        
        # Plot prediksi masa depan
        plt.plot(future_dates, future_prices, label='Future Prediction', color='green', linewidth=2, marker='o')
        
        # Hubungkan titik terakhir historis dengan prediksi pertama
        # Ensure future_dates is a list and not an int
        #if isinstance(future_dates, (list, np.ndarray)) and len(future_dates) > 0:
        #    plt.plot([last_dates[-1], future_dates[0]], [last_prices[-1], future_prices[0]], 
        #            color='green', linewidth=2, linestyle='--', alpha=0.7)
        
        #plt.title('Prediksi Harga 5 Hari ke Depan', fontsize=14, fontweight='bold')
        #plt.xlabel('Tanggal', fontsize=12)
        #plt.ylabel(f'Harga {symbol.upper()} (Rp)', fontsize=12)
        #plt.gca().yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'Rp{x:,.0f}'))
        #plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        #plt.xticks(rotation=45, ha='right')
        #plt.legend()
        #plt.grid(True, alpha=0.3)
        
        # Subplot 2: Prediksi Masa Depan
    if future_prices:
        plt.subplot(2, 1, 2)
        
        # Gabungkan data historis terbaru dengan prediksi
        last_prices = df['Close'].tail(10).values
        last_dates = df.index[-10:]
        
        # Fix: Ensure future_dates is properly created as a list
        future_dates = []
        for i in range(1, len(future_prices) + 1):
            future_date = datetime.datetime.now() + datetime.timedelta(days=i)
            future_dates.append(future_date)
        
        # Plot data historis terbaru
        plt.plot(last_dates, last_prices, label='Historical Price', color='blue', linewidth=2)
        
        # Plot prediksi masa depan
        plt.plot(future_dates, future_prices, label='Future Prediction', color='green', linewidth=2, marker='o')
        
        # Hubungkan titik terakhir historis dengan prediksi pertama
        # Fix: Proper type checking and indexing
        if len(future_dates) > 0 and len(last_dates) > 0 and len(last_prices) > 0 and len(future_prices) > 0:
            plt.plot([last_dates.iloc[-1], future_dates[0]], [last_prices[-1], future_prices[0]], 
                    color='green', linewidth=2, linestyle='--', alpha=0.7)
        
        plt.title('Prediksi Harga 5 Hari ke Depan', fontsize=14, fontweight='bold')
        plt.xlabel('Tanggal', fontsize=12)
        plt.ylabel(f'Harga {symbol.upper()} (Rp)', fontsize=12)
        plt.gca().yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'Rp{x:,.0f}'))
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.xticks(rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3)

    plt.tight_layout()

    # Simpan grafik
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'{symbol.replace(".", "_")}_prediction_{timestamp}.png'  # Fix: Replace dots
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"💾 Grafik disimpan sebagai {filename}")

    # Tampilkan beberapa prediksi terbaru dengan tanggal
    print(f"\n=== PREDIKSI TERBARU (TEST DATA) ===")
    num_predictions_to_show = min(5, len(predicted_rescaled))
    for i in range(num_predictions_to_show):
        date_idx = -(i+1)
        try:
            date_obj = pd.to_datetime(df.index[date_idx])
            date = date_obj.strftime('%Y-%m-%d')
        except:
            date = str(df.index[date_idx])[:10]
        
        actual_price = actual_rescaled[date_idx]
        predicted_price = predicted_rescaled[date_idx]
        difference = predicted_price - actual_price
        accuracy_single = max(0, (1 - abs(difference)/actual_price) * 100)  # Ensure non-negative
        print(f"{date}: Actual=Rp{actual_price:.2f}, Predicted=Rp{predicted_price:.2f} (Selisih: Rp{difference:+.2f}, Akurasi: {accuracy_single:.1f}%)")

    plt.show()
    print("\n=== SELESAI ===")
    print("Grafik ditampilkan dengan:")
    print("- Panel atas: Perbandingan prediksi vs actual pada data test")
    print("- Panel bawah: Prediksi 5 hari ke depan")
    print(f"- File tersimpan: {filename}")
    print("Tutup jendela grafik untuk melanjutkan.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error dalam eksekusi program: {e}")
        print("Program dihentikan.")