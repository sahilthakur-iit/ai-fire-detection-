from ultralytics import YOLO
if __name__=="__main__":
    m=YOLO(r"C:\Users\lenovo\Downloads\Smoke_Fire_Retrain\runs\yolov8n_merged_15ep\weights\last.pt")
    m.train(data=r"C:\Users\lenovo\Downloads\Smoke_Fire_Retrain\data.yaml",epochs=15,imgsz=640,batch=16,device=0,workers=1,amp=False,cache=False,
            optimizer="SGD",lr0=0.005,lrf=0.1,warmup_epochs=1,close_mosaic=3,patience=0,
            project=r"C:\Users\lenovo\Downloads\Smoke_Fire_Retrain\runs",name="yolov8n_merged_continue_15ep",exist_ok=True)
