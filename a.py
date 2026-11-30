import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
import plotly.graph_objects as go
import sympy as smp
from sympy.vector import cross
import streamlit as st


# chuan bi toa do cac diem tren day dien 
phi = np.linspace(0, 2*np.pi , 100, endpoint=False) # quy về hệ tòa độ cực với góc phi từ 0 -> 2 pi với khoảng băm là 100

def l(phi):
    return 1*np.array([np.cos(phi), np.sin(phi), np.zeros(len(phi))]) #hàm trả về 3 mảng là x,y,z sau đó sẽ gán 3 mảng vào lx,ly,lz

lx, ly, lz= l(phi)

# vẽ 2D đường dây điện mô phỏng bằng plotly
plt. figure ( figsize=(7,7))
plt.plot(np.append(lx, lx[0]),
         np.append(ly, ly[0]),
         '-o', markersize=2, color='blue')
plt.plot (lx,ly)
plt.xlabel('$x/R$',fontsize = 25)
plt.ylabel('$y/R$',fontsize = 25)

t,x,y,z = smp.symbols('t,x,y,z') # gán cho t x y z là các biến để sử dùng các hàm toán học như tích phân và nguyên hàm

l= 1* smp.Matrix([smp.cos(t),smp.sin(t),0]) # tao vecto vi tri cua mot diem tren day
r = smp.Matrix([x,y,z]) # tao vecto vi tri 
sep = r-l

integrand = smp.diff(l,t).cross(sep)/sep.norm()**3

#chuyển đổi công thức thô kệch thành các công thức có thể dùng tính toàn bằng py để tí nữa dùng vẽ đồ thị và truyền các giá trị từ các biến vào
dBx_dt= smp.lambdify([t,x,y,z],integrand[0])
dBy_dt= smp.lambdify([t,x,y,z],integrand[1])
dBz_dt= smp.lambdify([t,x,y,z],integrand[2])

#quad la ham de tinh tich phan, args dùng để truyền tham số cho các biến x y z đồng thời hàm quad trả ra hai giá trị là kết quả và sai số nên chỉ lấy giá trị đầu tiên [0] =_))
def B(x,y,z):
    return np.array([quad(dBx_dt, 0 , 2*np.pi, args=(x,y,z))[0],
                     quad(dBy_dt, 0, 2*np.pi, args=(x,y,z))[0],
                     quad(dBz_dt, 0, 2*np.pi, args=(x,y,z))[0]])

def B_roi_rac(x,y,z):

    Bx = 0
    By = 0
    Bz = 0

    for i in range(100):

        # Xác định hai đầu đoạn dây
        A = np.array([lx[i], ly[i], lz[i]])

        if i == 99:
            C = np.array([lx[0], ly[0], lz[0]])
        else:
            C = np.array([lx[i+1], ly[i+1], lz[i+1]])

        # Tính dL
        dL = C - A

        # Tính trung điểm đoạn dây
        M = (A+C)/2

        # Tính vectơ khoảng cách từ trung điểm đến điểm khảo sát
        r = np.array([x-M[0], y-M[1], z-M[2]])

        # Tính độ lớn khoảng cách
        r_norm = np.linalg.norm(r)

        # Tính dB
        dB = np.cross(dL,r)/r_norm**3

        # Cộng riêng từng thành phần từ trường
        Bx = Bx + dB[0]
        By = By + dB[1]
        Bz = Bz + dB[2]

    return np.array([Bx,By,Bz])


@st.cache_data
def calculate_field():

    x = np.linspace(-2, 2, 20)

    xv, yv, zv = np.meshgrid(x, x, x)

    B_field = np.vectorize(
        B_roi_rac,
        signature='(),(),()->(n)'
    )(xv, yv, zv)

    return xv, yv, zv, B_field # sign dùng để định nghĩa quy tắc tương ứng 3 mảng đầu vào sẽ trả về mảng đầu ra với n=3 tuong ứng với x,y,z + với lại cú pháp (xv,yv,zv) ở cuối tạo nên mảng bốn chiều

@st.cache_data
def calculate_field_integral():

    x = np.linspace(-2, 2, 20)

    xv, yv, zv = np.meshgrid(x, x, x)

    B_field_integral = np.vectorize(
        B,
        signature='(),(),()->(n)'
    )(xv, yv, zv)

    return xv, yv, zv, B_field_integral

xv, yv, zv, B_field = calculate_field()
Bx = B_field[:,:,:,0]
By = B_field[:,:,:,1]
Bz = B_field[:,:,:,2]


# Bộ dữ liệu tính bằng phương pháp tích phân
xv_integral, yv_integral, zv_integral, B_field_integral = calculate_field_integral()

Bx_integral = B_field_integral[:,:,:,0]
By_integral = B_field_integral[:,:,:,1]
Bz_integral = B_field_integral[:,:,:,2]

# tạo bộ lọc để loại bỏ các giá trị quá lớn hoặc quá nhỏ để vẽ hình đẹp hơn
Bx[Bx>20]=20
By[By>20]=20
Bz[Bz>20]=20

Bx[Bx<-20]=-20
By[By<-20]=-20
Bz[Bz<-20]=-20

Bx_integral[Bx_integral>20]=20
By_integral[By_integral>20]=20
Bz_integral[Bz_integral>20]=20

Bx_integral[Bx_integral<-20]=-20
By_integral[By_integral<-20]=-20
Bz_integral[Bz_integral<-20]=-20

threshold = 2.0

Bx[abs(Bx) < threshold] = 0
By[abs(By) < threshold] = 0
Bz[abs(Bz) < threshold] = 0

Bx_integral[abs(Bx_integral) < threshold] = 0
By_integral[abs(By_integral) < threshold] = 0
Bz_integral[abs(Bz_integral) < threshold] = 0

 # vẽ hìnhhhhh

data = go.Cone(x=xv.ravel(), y=yv.ravel(), z=zv.ravel(),
               u=Bx.ravel(), v=By.ravel(), w=Bz.ravel(),
               colorscale = 'Inferno' ,  colorbar =dict(title='Intensity'),
                sizemode = 'absolute', sizeref = 20 )
layout = go.Layout(title = r'Biot-savart Law', title_x=0.5,
                    scene= dict(xaxis_title=r'x/R',
                                yaxis_title=r'y/R',
                                zaxis_title=r'z/R',
                                aspectratio = dict(x=1,y=1,z=1),
                                camera_eye= dict(x=1.2,y=1.2,z=1.2)))

fig = go.Figure(data=data,layout=layout)
fig.add_scatter3d(x=lx,y=ly,z=lz, mode='lines',
                line=dict(color='green',width =10))


# tạo web


st.set_page_config(
    page_title="Biot-savart Law",
    page_icon="🤮",
    layout="wide"
)
col1, col2, col3 = st.columns([1, 4, 1])
with col2:
    st.title("MÔ PHỎNG TỪ TRƯỜNG CỦA VÒNG DÂY ĐIỆN")
st.subheader("1. Mô phỏng từ trường vòng dây dẫn điện")
st.write("Vẽ lại dây dẫn trong hệ tòa độ Oxy được chuẩn hóa")
col1, col2, col3 = st.columns([1.5,4,1])
with col2:
    st.pyplot(plt.gcf(),width=700)
st.write("Vẽ lại từ trường trong hệ tòa độ Oxyz")
st.plotly_chart(fig, use_container_width=True)

# Tạo khu vực nhập tọa độ
st.subheader("2. Nhập tọa độ điểm khảo sát")
st.markdown("""
Nhập tọa độ điểm khảo sát để tính toán vectơ từ trường
và độ lớn từ trường tại vị trí tương ứng.
""")
with st.form("coordinate_form"):
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        x0 = st.number_input("Tọa độ x/R", value=0.0, step=0.1)

    with col2:
        y0 = st.number_input("Tọa độ y/R", value=0.0, step=0.1)

    with col3:
        z0 = st.number_input("Tọa độ z/R", value=0.0, step=0.1)
    with col4:
        radius = st.number_input("Bán kính vòng dây (M)", value=1.0, step=0.1)  
    with col5:
        I = st.number_input("Dòng điện I (A)", value=1.0, step=0.1)
    submit = st.form_submit_button(
        "TÍNH TOÁN TỪ TRƯỜNG",
        use_container_width=True
    )

# Tính toán khi nhấn nút
if submit:

    # PHƯƠNG PHÁP RỜI RẠC 
    B_vector = B_roi_rac(x0, y0, z0)
    B_vector = B_vector * (I*(4*np.pi * 10**-7 ) / (4 * np.pi*radius))
    B_magnitude = np.linalg.norm(B_vector)

    # PHƯƠNG PHÁP TÍCH PHÂN (BỔ SUNG)
    B_vector_integral = B(x0, y0, z0)
    B_vector_integral = B_vector_integral * (I*(4*np.pi * 10**-7 ) / (4 * np.pi*radius))
    B_magnitude_integral = np.linalg.norm(B_vector_integral)

    # TÍNH SAI SỐ TUYỆT ĐỐI
    error = np.abs(B_vector - B_vector_integral)
    error_magnitude = abs(B_magnitude - B_magnitude_integral)

    st.divider()

    st.subheader("3. Kết quả tính toán")

    st.write(f"Điểm khảo sát: ({x0}, {y0}, {z0})")

    # KẾT QUẢ PHƯƠNG PHÁP RỜI RẠC
    st.markdown("### 3.1. Phương pháp rời rạc")

    col1, col2, col3 = st.columns(3)

    col1.metric("Bx", f"{B_vector[0]:.6f}")
    col2.metric("By", f"{B_vector[1]:.6f}")
    col3.metric("Bz", f"{B_vector[2]:.6f}")

    st.success(
        f"Độ lớn từ trường |B| = {B_magnitude:.6f}"
    )

    # KẾT QUẢ PHƯƠNG PHÁP TÍCH PHÂN
    st.markdown("### 3.2. Phương pháp tích phân")

    col1, col2, col3 = st.columns(3)

    col1.metric("Bx", f"{B_vector_integral[0]:.6f}")
    col2.metric("By", f"{B_vector_integral[1]:.6f}")
    col3.metric("Bz", f"{B_vector_integral[2]:.6f}")

    st.success(
        f"Độ lớn từ trường |B| = {B_magnitude_integral:.6f}"
    )

    # SAI SỐ TUYỆT ĐỐI
    st.markdown("### 3.3. Sai số tuyệt đối")

    col1, col2, col3 = st.columns(3)

    col1.metric("|ΔBx|", f"{error[0]:.8e}")
    col2.metric("|ΔBy|", f"{error[1]:.8e}")
    col3.metric("|ΔBz|", f"{error[2]:.8e}")

    st.info(
        f"Sai số tuyệt đối độ lớn từ trường: {error_magnitude:.8e}"
    )