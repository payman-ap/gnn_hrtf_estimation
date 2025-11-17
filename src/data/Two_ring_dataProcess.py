import numpy as np
import open3d as o3d
import trimesh as tm

def find_2_ring_neighbor_face(Adjacency_faces,NumberOfFaces):
    matrix = np.ones((NumberOfFaces, 9), dtype=int)
    for number in range(NumberOfFaces):
        index = np.array(np.where(Adjacency_faces == number))
        row = index[0][:]
        col = index[1][:]
        inves_col = abs(1 - col)
        a = Adjacency_faces[row[0]][inves_col[0]]
        neighbor_a = find_neighbor_face(a,Adjacency_faces)
        center_index_a = np.where(neighbor_a == number)
        neighbor_a = np.delete(neighbor_a,center_index_a)
        b = Adjacency_faces[row[1]][inves_col[1]]
        neighbor_b = find_neighbor_face(b, Adjacency_faces)
        center_index_b = np.where(neighbor_b == number)
        neighbor_b = np.delete(neighbor_b, center_index_b)
        c = Adjacency_faces[row[2]][inves_col[2]]
        neighbor_c  = find_neighbor_face(c, Adjacency_faces)
        center_index_c = np.where(neighbor_c == number)
        neighbor_c = np.delete(neighbor_c, center_index_c)
        two_ring = np.concatenate((neighbor_a,neighbor_b,neighbor_c),axis=0)
        one_ring = np.array([a , b, c])
        matrix[number, :] = np.concatenate((one_ring,two_ring),axis=0)
        print(matrix[number, :])
    return matrix
def find_neighbor_face(center_face,Adjacency_faces):
    index = np.array(np.where(Adjacency_faces == center_face))
    row = index[0][:]
    col = index[1][:]
    inves_col = abs(1 - col)
    a = Adjacency_faces[row[0]][inves_col[0]]
    b = Adjacency_faces[row[1]][inves_col[1]]
    c = Adjacency_faces[row[2]][inves_col[2]]
    neighbor = np.array([a , b , c])
    return neighbor

def find_two_ring_vertex_index(triangles,neighbor_index_list,NumberOfFaces):
    matrix = np.ones((NumberOfFaces, 12),dtype=int)
    ong_ring_neighbor_index_list = neighbor_index_list[:,0:3]
    one_ring_vertex_index = find_one_ring_vertex_index(triangles,ong_ring_neighbor_index_list,NumberOfFaces)
    for center_index in range(NumberOfFaces):
        First_center_face = ong_ring_neighbor_index_list[center_index][0]
        Second_center_face = ong_ring_neighbor_index_list[center_index][1]
        Third_center_face = ong_ring_neighbor_index_list[center_index][2]
        center_point_index = triangles[center_index,:]

        First_one_ring_points = one_ring_vertex_index[First_center_face,:]
        Second_one_ring_points = one_ring_vertex_index[Second_center_face,:]
        Third_one_ring_points = one_ring_vertex_index[Third_center_face,:]

        tem1 = np.setdiff1d(First_one_ring_points, center_point_index,True)
        if tem1.size == 2:
            tem1 = elimate(First_one_ring_points,center_point_index)

        tem2 = np.setdiff1d(Second_one_ring_points, center_point_index,True)
        if tem2.size == 2:
            tem2 = elimate(Second_one_ring_points,center_point_index)

        tem3 = np.setdiff1d(Third_one_ring_points, center_point_index,True)
        if tem3.size == 2:
            tem3 = elimate(Third_one_ring_points,center_point_index)

        tem = np.concatenate((center_point_index,tem1, tem2, tem3), axis=0)
        matrix[center_index][:] = tem
    return matrix
def elimate(ring_points,center_points):
    element1 = np.array(np.where(ring_points == center_points[0]))
    ring_points = np.delete(ring_points,element1[0,0])
    element2 = np.array(np.where(ring_points == center_points[1]))
    ring_points = np.delete(ring_points, element2[0,0])
    element3 = np.array(np.where(ring_points == center_points[2]))
    ring_points = np.delete(ring_points, element3[0,0])
    return ring_points


def find_one_ring_vertex_index(triangles,neighbor_index_list,NumberOfFaces):
    matrix = np.ones((NumberOfFaces, 6),dtype=int)
    for center_index in range(NumberOfFaces):
        neighbor_1_index = neighbor_index_list[center_index][0]
        neighbor_2_index = neighbor_index_list[center_index][1]
        neighbor_3_index = neighbor_index_list[center_index][2]
        points_center = triangles[center_index,:]
        points_neighbor_1 = triangles[neighbor_1_index,:]
        points_neighbor_2 = triangles[neighbor_2_index, :]
        points_neighbor_3 = triangles[neighbor_3_index, :]
        tem1 = np.concatenate( (np.setdiff1d(points_center,points_neighbor_1) , np.setdiff1d(points_neighbor_1,points_center)) ,axis = 0  )
        tem2 = np.concatenate( (np.setdiff1d(points_center,points_neighbor_2) , np.setdiff1d(points_neighbor_2,points_center)) ,axis = 0  )
        tem3 = np.concatenate( (np.setdiff1d(points_center,points_neighbor_3) , np.setdiff1d(points_neighbor_3,points_center)) ,axis = 0  )
        tem = np.concatenate((tem1,tem2,tem3),axis=0)
        matrix[center_index,:] = tem
    return matrix

def calculate_angle(vector_1,vector_2):
    vector_1 = np.array(vector_1)
    vector_2 = np.array(vector_2)
    norm_1 = np.sqrt(vector_1.dot(vector_1))
    norm_2 = np.sqrt(vector_2.dot(vector_2))
    cross = vector_1.dot(vector_2)
    cos_value = cross/(norm_1*norm_2)
    angle = np.arccos(cos_value)
    return angle

def calculate_angle_matrix(Face_normals_list,neighbor_index_list):
    Number_Face = Face_normals_list.shape[0]
    matrix = np.ones((Number_Face,3))
    for i in range(Number_Face):
        neighbor_1_index = neighbor_index_list[i][0]
        neighbor_2_index = neighbor_index_list[i][1]
        neighbor_3_index = neighbor_index_list[i][2]
        center_face_normals = Face_normals_list[i,:]
        neighbor_1_normals = Face_normals_list[neighbor_1_index,:]
        neighbor_2_normals = Face_normals_list[neighbor_2_index, :]
        neighbor_3_normals = Face_normals_list[neighbor_3_index, :]
        angle_1 = calculate_angle(center_face_normals,neighbor_1_normals)
        angle_2 = calculate_angle(center_face_normals, neighbor_2_normals)
        angle_3 = calculate_angle(center_face_normals, neighbor_3_normals)
        matrix[i,:] = [angle_1,angle_2,angle_3]
    return matrix

def calculate_two_ring_angle_matrix(Face_normals_list,neighbor_index_list,NumberOfFaces):
    matrix = np.ones((NumberOfFaces,9))
    one_ring_angle_matrix = calculate_angle_matrix(Face_normals_list,neighbor_index_list)
    for center_index in range(NumberOfFaces):
        First_center_face = neighbor_index_list[center_index][0]
        Second_center_face = neighbor_index_list[center_index][1]
        Third_center_face = neighbor_index_list[center_index][2]
        one_ring_angle_First_face = one_ring_angle_matrix[First_center_face][:]
        one_ring_angle_Second_face = one_ring_angle_matrix[Second_center_face][:]
        one_ring_angle_Third_face = one_ring_angle_matrix[Third_center_face][:]
        matrix[center_index, :] = np.concatenate((one_ring_angle_First_face, one_ring_angle_Second_face,
                                                 one_ring_angle_Third_face),axis = 0)
    return matrix

def calculate_face_normal_matrix(Face_normals_list,neighbor_index_list):
    Number_Face = Face_normals_list.shape[0]
    matrix = np.ones((Number_Face, 30))
    for i in range(Number_Face):
        neighbor_1_index = neighbor_index_list[i][0]
        neighbor_2_index = neighbor_index_list[i][1]
        neighbor_3_index = neighbor_index_list[i][2]
        neighbor_4_index = neighbor_index_list[i][3]
        neighbor_5_index = neighbor_index_list[i][4]
        neighbor_6_index = neighbor_index_list[i][5]
        neighbor_7_index = neighbor_index_list[i][6]
        neighbor_8_index = neighbor_index_list[i][7]
        neighbor_9_index = neighbor_index_list[i][8]
        neighbor_1_normals = Face_normals_list[neighbor_1_index, :]
        neighbor_2_normals = Face_normals_list[neighbor_2_index, :]
        neighbor_3_normals = Face_normals_list[neighbor_3_index, :]
        neighbor_4_normals = Face_normals_list[neighbor_4_index, :]
        neighbor_5_normals = Face_normals_list[neighbor_5_index, :]
        neighbor_6_normals = Face_normals_list[neighbor_6_index, :]
        neighbor_7_normals = Face_normals_list[neighbor_7_index, :]
        neighbor_8_normals = Face_normals_list[neighbor_8_index, :]
        neighbor_9_normals = Face_normals_list[neighbor_9_index, :]
        center_normals = Face_normals_list[i, :]
        matrix[i, :] = np.concatenate((center_normals, neighbor_1_normals, neighbor_2_normals, neighbor_3_normals,
                                       neighbor_4_normals, neighbor_5_normals, neighbor_6_normals, neighbor_7_normals,
                                       neighbor_8_normals, neighbor_9_normals))
    return matrix

def calculate_Two_ring_gaussian_curvature_matrix(Two_ring_Neighbor_points,NumberOfFaces,curvature_vertices):
    matrix = np.ones((NumberOfFaces, 12))
    for centerface in range(NumberOfFaces):
        matrix[centerface][0] = curvature_vertices[Two_ring_Neighbor_points[centerface][0]]
        matrix[centerface][1] = curvature_vertices[Two_ring_Neighbor_points[centerface][1]]
        matrix[centerface][2] = curvature_vertices[Two_ring_Neighbor_points[centerface][2]]
        matrix[centerface][3] = curvature_vertices[Two_ring_Neighbor_points[centerface][3]]
        matrix[centerface][4] = curvature_vertices[Two_ring_Neighbor_points[centerface][4]]
        matrix[centerface][5]= curvature_vertices[Two_ring_Neighbor_points[centerface][5]]
        matrix[centerface][6] = curvature_vertices[Two_ring_Neighbor_points[centerface][6]]
        matrix[centerface][7] = curvature_vertices[Two_ring_Neighbor_points[centerface][7]]
        matrix[centerface][8] = curvature_vertices[Two_ring_Neighbor_points[centerface][8]]
        matrix[centerface][9] = curvature_vertices[Two_ring_Neighbor_points[centerface][9]]
        matrix[centerface][10] = curvature_vertices[Two_ring_Neighbor_points[centerface][10]]
        matrix[centerface][11] = curvature_vertices[Two_ring_Neighbor_points[centerface][11]]
    return matrix

def calculate_Two_ring_points_coor(Vertices,Two_ring_Neighbor_points,NumberOfFaces):
    matrix = np.ones((NumberOfFaces, 36))
    for centerface in range(NumberOfFaces):
        point_index = Two_ring_Neighbor_points[centerface,:]
        matrix[centerface, :] = np.concatenate(
            (Vertices[point_index[0]], Vertices[point_index[1]], Vertices[point_index[2]],
             Vertices[point_index[3]], Vertices[point_index[4]], Vertices[point_index[5]],
             Vertices[point_index[6]], Vertices[point_index[7]], Vertices[point_index[8]],
             Vertices[point_index[9]], Vertices[point_index[10]], Vertices[point_index[11]]))
    return matrix
def calculate_Two_ring_points_normals(Two_ring_Neighbor_points,NumberOfFaces,vertices_normals):
    matrix = np.ones((NumberOfFaces, 36))
    for centerface in range(NumberOfFaces):
        point_index = Two_ring_Neighbor_points[centerface, :]
        matrix[centerface, :] = np.concatenate(
            (vertices_normals[point_index[0]], vertices_normals[point_index[1]], vertices_normals[point_index[2]],
             vertices_normals[point_index[3]], vertices_normals[point_index[4]], vertices_normals[point_index[5]],
             vertices_normals[point_index[6]], vertices_normals[point_index[7]], vertices_normals[point_index[8]],
             vertices_normals[point_index[9]], vertices_normals[point_index[10]], vertices_normals[point_index[11]]
             ))
    return matrix
def calculate_label(NumberOfFaces,vertex_color_matrix,triangles):
    matrix = np.full((NumberOfFaces, 1),0b00)
    ear_points_index_right = np.where(vertex_color_matrix[:,0] == 0.67)
    ear_points_index_right = np.asarray(ear_points_index_right)
    ear_points_index_left = np.where(vertex_color_matrix[:,2] == 1)
    ear_points_index_left = np.asarray(ear_points_index_left)
    for points in range(len(ear_points_index_right[0][:])):
        ear_right = ear_points_index_right[0,points]
        triangle_index = np.array(np.where(triangles == ear_right))
        matrix[triangle_index[0,:],0] = 0b01
    for points in range(len(ear_points_index_left[0][:])):
        ear_left = ear_points_index_left[0,points]
        triangle_index = np.array(np.where(triangles == ear_left))
        matrix[triangle_index[0, :], 0] = 0b10
    return matrix


#####################################-------Data Object------###########################################
class data_set:
    def __init__(self,mesh_tm,mesh):
        self.mesh = mesh
        self.mesh_tm = mesh_tm
        self.Number_Faces = 0  # default
        self.Two_ring_neighbor_points = np.ones(((self.Number_Faces, 12)))  # default
        self.Two_ring_neighbor_face_index = np.ones((self.Number_Faces, 9))  # default
        self.Two_ring_Angle_matrix = np.ones((self.Number_Faces, 9))  # default   feature
        self.Two_ring_Face_normal_matrix = np.ones((self.Number_Faces, 30))  # default  feature
        self.Two_ring_gaussian_curvature_matrix = np.ones((self.Number_Faces, 12))  # default   feature
        self.Two_ring_points_coordinate_matrix = np.ones((self.Number_Faces, 36))  # default      feature
        self.Two_ring_points_normal_matrix = np.ones((self.Number_Faces, 36))  # default      feature
        self.label = np.ones((self.Number_Faces, 1))
        self.feature_dict = {}
    def copmute_features(self):
        # Get w Ring Neighborhood Faces Index_Matrix
        adjacency_faces = np.asarray(self.mesh_tm.face_adjacency)
        Faces = np.asarray(mesh_tm.faces)
        self.Number_Faces = Faces.shape[0]
        self.Two_ring_neighbor_face_index = find_2_ring_neighbor_face(adjacency_faces, self.Number_Faces)
        # Get Triangle 3_points
        triangles = np.asarray(self.mesh.triangles)
        # Get Two_ring_Neighbor_Point's index
        self.Two_ring_neighbor_points = find_two_ring_vertex_index(triangles, self.Two_ring_neighbor_face_index,
                                                                   self.Number_Faces)
        # Get Face Normals list
        mesh.compute_triangle_normals()
        Face_normals_matrix = np.asarray(mesh.triangle_normals)
        # Get Vertex Normals list
        mesh.compute_vertex_normals()
        vertices_normals_matrix = np.asarray(mesh.vertex_normals)
        # Get Vertex Colors
        Colors = np.asarray((mesh.vertex_colors))
        # Get Gaussian Curvature vectors
        Vertices = np.asarray(self.mesh.vertices)
        curvature_vertices = tm.curvature.discrete_gaussian_curvature_measure(mesh_tm, Vertices, 0)

        # Get Two_Ring_Angle Feature Matrix
        self.Two_ring_Angle_matrix = calculate_two_ring_angle_matrix(Face_normals_matrix,
                                                                     self.Two_ring_neighbor_face_index,
                                                                     self.Number_Faces)  # 9 dimension
        # Get Two_Ring_Face Normal Feature Matrix
        self.Two_ring_Face_normal_matrix = calculate_face_normal_matrix(Face_normals_matrix,
                                                                        self.Two_ring_neighbor_face_index)  # 30 dimension
        # Get Two_Ring gaussian curvature Matrix
        self.Two_ring_gaussian_curvature_matrix = calculate_Two_ring_gaussian_curvature_matrix(
            self.Two_ring_neighbor_points, self.Number_Faces, curvature_vertices)  # 12 dimension

        # Get Two_Ring_Point_coordinate
        self.Two_ring_points_coordinate_matrix = calculate_Two_ring_points_coor(Vertices, self.Two_ring_neighbor_points,
                                                                                self.Number_Faces)
        # Get Two_Ring_Point_normals
        self.Two_ring_points_normal_matrix = calculate_Two_ring_points_normals(self.Two_ring_neighbor_points,
                                                                               self.Number_Faces,
                                                                               vertices_normals_matrix)
        # Get Label
        self.label = calculate_label(self.Number_Faces, np.round(Colors, 2),triangles)  # 00:head 1:right ear red aa0000 2:left ear blue 0000ff
        # Get dictionary
        self.feature_dict = {'one_ring_neighbors': self.Two_ring_neighbor_face_index,
                             'one_ring_face_normals': self.Two_ring_Face_normal_matrix,
                             'one_ring_gaussian_curvatures': self.Two_ring_gaussian_curvature_matrix,
                             'one_ring_points_coordinate': self.Two_ring_points_coordinate_matrix,
                             'one_ring_points_normals': self.Two_ring_points_normal_matrix,
                             'one_ring_angle': self.Two_ring_Angle_matrix,
                             'label': self.label}


if __name__ == "__main__":
    mesh = o3d.io.read_triangle_mesh('pp1_down.ply')
    mesh_tm = tm.load_mesh('pp1_down.ply')
    a = mesh_tm.is_watertight
    head = data_set(mesh_tm, mesh)
    head.copmute_features()
    # Final DataSet
    DataSet = head.feature_dict



