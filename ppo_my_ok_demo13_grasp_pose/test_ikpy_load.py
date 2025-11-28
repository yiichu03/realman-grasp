import ikpy.chain
import sys

# --- 修改为你简化的 URDF 文件路径 ---
urdf_file_path = '/home/kewei/17robo/01mydemo/urdf_01/GEN72.urdf'
# --- 修改结束 ---

print(f"Attempting to load URDF: {urdf_file_path}")

try:
    # 最简单的加载方式
    my_chain = ikpy.chain.Chain.from_urdf_file(urdf_file_path)
    print("\n--- Chain Loaded Successfully ---")

    print(f"\nNumber of links found: {len(my_chain.links)}")
    print("Listing links and associated joints:")
    joints_found = []
    for i, link in enumerate(my_chain.links):
        print(f"  Link {i}: Name='{link.name}'", end='')
        if hasattr(link, 'joint') and link.joint is not None:
            joint_name = getattr(link.joint, 'name', 'N/A')
            joint_type = getattr(link.joint, 'joint_type', 'N/A')
            print(f", Joint: Name='{joint_name}', Type='{joint_type}'")
            if joint_name != 'N/A':
                joints_found.append(joint_name)
        else:
            print(", No joint associated.")

    print(f"\nJoint names extracted from chain object: {joints_found}")

    # 尝试访问 active links (即使我们没设置 mask，看看默认是什么)
    print("\nAttempting to list active links/joints:")
    try:
        active_links = my_chain.active_links
        print(f"Number of active links: {len(active_links)}")
        for i, link in enumerate(active_links):
             print(f"  Active Link {i}: Name='{link.name}'", end='')
             if hasattr(link, 'joint') and link.joint is not None:
                 joint_name = getattr(link.joint, 'name', 'N/A')
                 joint_type = getattr(link.joint, 'joint_type', 'N/A')
                 print(f", Joint: Name='{joint_name}', Type='{joint_type}'")
             else:
                  print(", No joint associated.")
    except Exception as e_active:
        print(f"Error accessing active_links: {e_active}")

except FileNotFoundError:
    print(f"ERROR: URDF file not found at {urdf_file_path}", file=sys.stderr)
except Exception as e:
    print(f"\n--- ERROR Loading Chain ---", file=sys.stderr)
    print(f"An unexpected error occurred: {e}", file=sys.stderr)
    import traceback
    traceback.print_exc()

