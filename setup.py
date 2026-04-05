from setuptools import find_packages, setup
from typing import List

HYPEN_E_DOT = '-e .'

def get_requirements(file_path: str) -> List[str]:
    '''
    Hàm này trả về danh sách các thư viện cần cài đặt từ file requirements.txt
    '''
    requirements = []
    with open(file_path) as file_obj:
        # Đọc tất cả các dòng
        lines = file_obj.readlines()
        
        # 1. Loại bỏ dấu xuống dòng (\n)
        # 2. Loại bỏ khoảng trắng thừa ở đầu/cuối (strip)
        # 3. Chỉ lấy các dòng không trống (if req.strip())
        requirements = [req.replace("\n", "").strip() for req in lines if req.strip()]

        # Loại bỏ '-e .' nếu nó tồn tại trong danh sách
        if HYPEN_E_DOT in requirements:
            requirements.remove(HYPEN_E_DOT)
            
    return requirements

setup(
    name='protein_sequence_families_classifier',
    version='0.0.1',
    author='Dang Trong Bao Thi',
    author_email='dangtrong.baothi@gmail.com',
    packages=find_packages(),
    install_requires=get_requirements('requirements.txt')
)